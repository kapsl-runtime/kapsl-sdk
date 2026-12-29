//! The bytes of an ONNX model's tensors, read from its graph.
//!
//! A graph may keep its tensors in files beside it ("external data"), and
//! large models have to: the `.onnx` file is then about a megabyte and the
//! weights are gigabytes. So the size of that file says nothing about the
//! memory of the model.
//!
//! The graph states the type and the shape of every tensor. They are read
//! from there, so the files beside it need not be in place yet, and a file
//! that several graphs share counts in each graph with what that graph uses.

use kapsl_engine_api::EngineError;
use std::fs::File;
use std::io::{self, BufReader, Error, ErrorKind, Read};
use std::path::Path;

/// `TensorProto.DataType.FLOAT16`.
const FLOAT16: u64 = 10;
/// `TensorProto.DataLocation.EXTERNAL`.
const EXTERNAL: u64 = 1;
/// Messages within messages that are followed; a subgraph is three. The limit
/// keeps a broken file from exhausting the stack.
const MAX_DEPTH: usize = 64;

/// The bytes of an ONNX model's graph file and of the tensors beside it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OnnxModelBytes {
    /// The `.onnx` file, with the tensors it holds itself.
    pub graph: usize,
    /// The tensors the graph keeps in other files.
    pub external: usize,
    /// The part of both that is fp16.
    pub half: usize,
}

impl OnnxModelBytes {
    /// Read them from the graph at `model_path`. No tensor data is read.
    ///
    /// A file that is not a valid graph counts with its own size and what was
    /// read up to the fault: loading it is what reports the fault.
    pub fn read(model_path: &Path) -> Result<Self, EngineError> {
        Self::read_graph(model_path).map_err(|source| EngineError::ModelLoadError {
            path: model_path.display().to_string(),
            source: Box::new(source),
        })
    }

    fn read_graph(model_path: &Path) -> io::Result<Self> {
        let file = File::open(model_path)?;
        let size = file.metadata()?.len();
        let mut reader = GraphReader {
            file: BufReader::new(file),
            at: 0,
            external: 0,
            half: 0,
        };
        match reader.message(Message::Model, size, 0) {
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::InvalidData | ErrorKind::UnexpectedEof
                ) =>
            {
                log::warn!(
                    "Cannot read the tensors of ONNX graph {}: {error}",
                    model_path.display()
                );
            }
            read => read?,
        }
        let bytes = |count: u64| usize::try_from(count).unwrap_or(usize::MAX);
        Ok(Self {
            graph: bytes(size),
            external: bytes(reader.external),
            half: bytes(reader.half),
        })
    }

    /// The model as its files store it, which is what a GPU holds.
    pub fn stored(&self) -> usize {
        self.graph.saturating_add(self.external)
    }

    /// The model on the CPU. ONNX Runtime has no fp16 kernels there for most
    /// operators: it converts their weights to fp32 when they first run and
    /// keeps the result, so an fp16 tensor takes twice its stored size.
    pub fn on_cpu(&self) -> usize {
        self.stored().saturating_add(self.half)
    }
}

/// The messages of `onnx.proto` that lead to a tensor.
#[derive(Clone, Copy)]
enum Message {
    Model,
    Function,
    Graph,
    Node,
    Attribute,
    SparseTensor,
    Tensor,
}

impl Message {
    /// The message in field `number` of this one, if it can lead to a tensor.
    fn nested(self, number: u64) -> Option<Self> {
        Some(match (self, number) {
            (Self::Model, 7) => Self::Graph,
            (Self::Model, 25) => Self::Function,
            (Self::Function, 7) | (Self::Graph, 1) => Self::Node,
            (Self::Graph, 5) => Self::Tensor,
            (Self::Graph, 15) => Self::SparseTensor,
            (Self::Node, 5) => Self::Attribute,
            (Self::Attribute, 5 | 10) => Self::Tensor,
            (Self::Attribute, 6 | 11) => Self::Graph,
            (Self::Attribute, 22 | 23) => Self::SparseTensor,
            (Self::SparseTensor, 1 | 2) => Self::Tensor,
            _ => return None,
        })
    }
}

/// The value of a protobuf field.
enum Value {
    Number(u64),
    /// A message, a string or packed numbers, up to this offset in the file.
    Until(u64),
    /// A fixed-width number. No field that matters here has one.
    Fixed,
}

struct GraphReader {
    file: BufReader<File>,
    /// Offset in the file.
    at: u64,
    external: u64,
    half: u64,
}

impl GraphReader {
    /// Add up the tensors in the message that ends at `end`.
    fn message(&mut self, message: Message, end: u64, depth: usize) -> io::Result<()> {
        if matches!(message, Message::Tensor) {
            return self.tensor(end);
        }
        if depth > MAX_DEPTH {
            return Err(invalid("its graphs are nested too deep"));
        }
        while let Some((number, value)) = self.field(end)? {
            if let Value::Until(stop) = value {
                if let Some(nested) = message.nested(number) {
                    self.message(nested, stop, depth + 1)?;
                }
                self.skip_to(stop)?;
            }
        }
        Ok(())
    }

    /// Add the `TensorProto` that ends at `end`.
    fn tensor(&mut self, end: u64) -> io::Result<()> {
        let mut elements = 1u64;
        let mut data_type = 0;
        let mut location = 0;
        let mut length = None;
        while let Some((number, value)) = self.field(end)? {
            match (number, value) {
                (1, Value::Number(dim)) => elements = times(elements, dim)?,
                (1, Value::Until(stop)) => {
                    while self.at < stop {
                        elements = times(elements, self.varint()?)?;
                    }
                }
                (2, Value::Number(number)) => data_type = number,
                (13, Value::Until(stop)) => length = self.external_length(stop)?.or(length),
                (14, Value::Number(number)) => location = number,
                (_, Value::Until(stop)) => self.skip_to(stop)?,
                _ => {}
            }
        }
        // A type this does not know has the length its entry states.
        let bytes = match element_bits(data_type) {
            Some(bits) => elements.saturating_mul(bits).div_ceil(8),
            None => length.unwrap_or(0),
        };
        if location == EXTERNAL {
            self.external = self.external.saturating_add(bytes);
        }
        if data_type == FLOAT16 {
            self.half = self.half.saturating_add(bytes);
        }
        Ok(())
    }

    /// The number in an `external_data` entry that ends at `end`, if the
    /// entry is the tensor's `length`.
    fn external_length(&mut self, end: u64) -> io::Result<Option<u64>> {
        let (mut key, mut value) = (String::new(), String::new());
        while let Some((number, field)) = self.field(end)? {
            if let Value::Until(stop) = field {
                match number {
                    1 => key = self.text(stop)?,
                    2 => value = self.text(stop)?,
                    _ => self.skip_to(stop)?,
                }
            }
        }
        Ok(if key == "length" {
            value.parse().ok()
        } else {
            None
        })
    }

    /// The next field of the message that ends at `end`.
    fn field(&mut self, end: u64) -> io::Result<Option<(u64, Value)>> {
        if self.at >= end {
            return Ok(None);
        }
        let tag = self.varint()?;
        let value = match tag & 7 {
            0 => Value::Number(self.varint()?),
            1 => {
                self.skip_to(self.at.saturating_add(8))?;
                Value::Fixed
            }
            2 => {
                let length = self.varint()?;
                Value::Until(self.at.saturating_add(length))
            }
            5 => {
                self.skip_to(self.at.saturating_add(4))?;
                Value::Fixed
            }
            _ => return Err(invalid("it has a field of an unknown kind")),
        };
        let stop = match value {
            Value::Until(stop) => stop,
            _ => self.at,
        };
        if tag >> 3 == 0 || stop > end {
            return Err(invalid("it has a field outside its message"));
        }
        Ok(Some((tag >> 3, value)))
    }

    fn varint(&mut self) -> io::Result<u64> {
        let mut number = 0u64;
        for shift in (0..64).step_by(7) {
            let mut byte = [0u8];
            self.file.read_exact(&mut byte)?;
            self.at += 1;
            number |= u64::from(byte[0] & 0x7f) << shift;
            if byte[0] < 0x80 {
                return Ok(number);
            }
        }
        Err(invalid("it has a number of more than 64 bits"))
    }

    fn text(&mut self, end: u64) -> io::Result<String> {
        let mut bytes = Vec::new();
        self.file
            .by_ref()
            .take(end - self.at)
            .read_to_end(&mut bytes)?;
        self.at = end;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn skip_to(&mut self, offset: u64) -> io::Result<()> {
        let distance = offset
            .checked_sub(self.at)
            .and_then(|distance| i64::try_from(distance).ok())
            .ok_or_else(|| invalid("it has a field outside its message"))?;
        self.file.seek_relative(distance)?;
        self.at = offset;
        Ok(())
    }
}

/// `elements` times another dimension of the shape.
fn times(elements: u64, dim: u64) -> io::Result<u64> {
    // Negative dimensions are 64-bit two's complement.
    if i64::try_from(dim).is_err() {
        return Err(invalid("a tensor has a negative dimension"));
    }
    Ok(elements.saturating_mul(dim))
}

/// Bits of one element of a `TensorProto.DataType`.
fn element_bits(data_type: u64) -> Option<u64> {
    Some(match data_type {
        // complex128
        15 => 128,
        // int64, double, uint64, complex64
        7 | 11 | 13 | 14 => 64,
        // float, int32, uint32
        1 | 6 | 12 => 32,
        // uint16, int16, float16, bfloat16
        4 | 5 | FLOAT16 | 16 => 16,
        // uint8, int8, bool, the float8 types
        2 | 3 | 9 | 17..=20 | 24 => 8,
        // uint4, int4, float4e2m1
        21..=23 => 4,
        // uint2, int2
        25 | 26 => 2,
        _ => return None,
    })
}

fn invalid(what: &str) -> Error {
    Error::new(ErrorKind::InvalidData, what)
}

#[path = "onnx_bytes_tests.rs"]
mod onnx_bytes_tests;
