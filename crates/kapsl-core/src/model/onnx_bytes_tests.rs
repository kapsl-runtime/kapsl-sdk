//! Tests for the bytes of an ONNX model's tensors.

#[cfg(test)]
mod tests {
    use super::super::{OnnxModelBytes, FLOAT16};
    use std::fs;
    use std::path::{Path, PathBuf};

    /// Graphs written by the `onnx` package, see `make.py` beside them.
    fn fixture(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/onnx-external-data")
            .join(name)
    }

    fn file_size(path: &Path) -> usize {
        fs::metadata(path).unwrap().len() as usize
    }

    /// The bytes read from a graph file with this content.
    fn read(content: &[u8]) -> OnnxModelBytes {
        let directory = tempfile::tempdir().unwrap();
        let model = directory.path().join("model.onnx");
        fs::write(&model, content).unwrap();
        OnnxModelBytes::read(&model).unwrap()
    }

    fn varint(mut number: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        while number >= 0x80 {
            bytes.push(number as u8 | 0x80);
            number >>= 7;
        }
        bytes.push(number as u8);
        bytes
    }

    fn number(field: u64, number: u64) -> Vec<u8> {
        [varint(field << 3), varint(number)].concat()
    }

    fn message(field: u64, content: &[u8]) -> Vec<u8> {
        [
            varint(field << 3 | 2),
            varint(content.len() as u64),
            content.to_vec(),
        ]
        .concat()
    }

    /// A model with one initializer.
    fn model(tensor: &[u8]) -> Vec<u8> {
        message(7, &message(5, tensor))
    }

    #[test]
    fn tensors_beside_the_graph_count() {
        let model = fixture("matmul.onnx");
        let bytes = OnnxModelBytes::read(&model).unwrap();
        assert_eq!(
            bytes,
            OnnxModelBytes {
                graph: file_size(&model),
                external: file_size(&fixture("matmul.onnx_data")),
                // One of the two 16 x 16 matrices.
                half: 512,
            }
        );
        assert_eq!(bytes.stored(), bytes.graph + 1024 + 512);
        assert_eq!(bytes.on_cpu(), bytes.graph + 1024 + 2 * 512);
    }

    #[test]
    fn tensors_of_subgraphs_and_attributes_count() {
        let bytes = OnnxModelBytes::read(&fixture("nested.onnx")).unwrap();
        assert_eq!(bytes.external, file_size(&fixture("nested.onnx_data")));
    }

    #[test]
    fn the_files_beside_the_graph_need_not_be_there() {
        let directory = tempfile::tempdir().unwrap();
        let model = directory.path().join("model.onnx");
        fs::copy(fixture("matmul.onnx"), &model).unwrap();
        assert_eq!(OnnxModelBytes::read(&model).unwrap().external, 1536);
    }

    #[test]
    fn a_tensor_in_the_graph_counts_with_the_graph() {
        let data = [0u8; 12];
        let tensor = [number(1, 6), number(2, FLOAT16), message(9, &data)].concat();
        let content = model(&tensor);
        assert_eq!(
            read(&content),
            OnnxModelBytes {
                graph: content.len(),
                external: 0,
                half: 12,
            }
        );
    }

    #[test]
    fn the_shape_and_the_type_give_the_size() {
        let external = |shape: &[u8], data_type| {
            read(&model(
                &[shape, &number(2, data_type), &number(14, 1)].concat(),
            ))
            .external
        };
        let shape = [number(1, 3), number(1, 5)].concat();
        let packed = message(1, &[3, 5]);
        for shape in [&shape, &packed] {
            assert_eq!(external(shape, 1), 60, "fp32");
            assert_eq!(external(shape, 3), 15, "int8");
            assert_eq!(external(shape, 22), 8, "int4, two to a byte");
        }
        assert_eq!(external(&[], 1), 4, "a scalar");
        assert_eq!(external(&number(1, 0), 1), 0, "an empty tensor");
    }

    #[test]
    fn a_tensor_of_an_unknown_type_has_its_stated_length() {
        let entry =
            |key: &[u8], value: &[u8]| message(13, &[message(1, key), message(2, value)].concat());
        let tensor = [
            number(1, 4),
            number(2, 99),
            entry(b"location", b"weights"),
            entry(b"length", b"4096"),
            entry(b"offset", b"512"),
            number(14, 1),
        ]
        .concat();
        assert_eq!(read(&model(&tensor)).external, 4096);
    }

    #[test]
    fn a_file_that_is_not_a_graph_has_its_own_size() {
        // A tensor that counts, then a fault.
        let tensor = [number(1, 2), number(2, 1), number(14, 1)].concat();
        let faults: [&[u8]; 6] = [
            // Field number 0.
            &[0; 128],
            // A message that ends after the file.
            &[0x3a, 0x7f],
            // A number that does not end.
            &[0x08, 0xff],
            // The end of a group.
            &[0x0c],
            // A negative dimension.
            &model(&number(1, u64::MAX)),
            // Packed dimensions that end after their field.
            &model(&message(1, &[0x80])),
        ];
        for fault in faults {
            let content = [&model(&tensor), fault].concat();
            let bytes = read(&content);
            assert_eq!((bytes.graph, bytes.external), (content.len(), 8));
        }
        assert_eq!(read(&[]), OnnxModelBytes::default());
    }

    #[test]
    fn graphs_nested_without_end_are_not_followed() {
        let mut graph = Vec::new();
        for _ in 0..10_000 {
            graph = message(1, &message(5, &message(6, &graph)));
        }
        let content = message(7, &graph);
        assert_eq!(read(&content).graph, content.len());
    }

    #[test]
    fn a_missing_graph_is_an_error() {
        let error = OnnxModelBytes::read(&fixture("missing.onnx")).unwrap_err();
        assert!(error.to_string().contains("missing.onnx"), "{error}");
    }
}
