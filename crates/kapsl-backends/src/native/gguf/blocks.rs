//! KV blocks of a session: allocation on demand, release, and the
//! block tables mirrored on the device.

use crate::gguf_native::inner::BackendInner;
use kapsl_engine_api::EngineError;
use kapsl_hal::gpu_arena::{GpuBuffer, PoolAllocationClass};
use std::sync::atomic::Ordering;

impl BackendInner {
    // ── Block management ─────────────────────────────────────────────────

    pub(super) fn ensure_block(
        &mut self,
        block_tables: &mut Vec<Vec<i32>>,
        position: usize,
    ) -> Result<(), EngineError> {
        let block_size = self.block_pool.block_size();
        let num_layers = self.config.num_hidden_layers;
        let logical = position / block_size;
        if block_tables.is_empty() {
            block_tables.resize(num_layers, Vec::new());
        }
        let current_blocks = block_tables.first().map_or(0, Vec::len);
        if block_tables
            .iter()
            .any(|table| table.len() != current_blocks)
        {
            return Err(EngineError::backend(
                "inconsistent KV block table lengths; refusing to allocate",
            ));
        }
        if current_blocks <= logical {
            let cap = self.pool_cap.load(Ordering::Relaxed);
            if self.allocated_blocks + num_layers > cap {
                return Err(EngineError::backend(format!(
                    "KV block quota exceeded: {}/{} blocks used",
                    self.allocated_blocks, cap,
                )));
            }

            let mut allocated = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                match self.block_pool.alloc_block() {
                    Ok(phys) => allocated.push(phys),
                    Err(e) => {
                        for phys in allocated {
                            self.block_pool.free_block(phys);
                        }
                        return Err(EngineError::backend(format!("block alloc: {e}")));
                    }
                }
            }

            for (table, phys) in block_tables.iter_mut().zip(allocated) {
                table.push(phys as i32);
            }
            self.allocated_blocks += num_layers;
        }
        Ok(())
    }

    pub(super) fn free_block_tables(&mut self, block_tables: &[Vec<i32>]) {
        for lt in block_tables {
            for &p in lt {
                self.block_pool.free_block(p as u32);
                self.allocated_blocks = self.allocated_blocks.saturating_sub(1);
            }
        }
    }

    pub(super) fn sync_gpu_block_tables(
        &mut self,
        block_tables: &[Vec<i32>],
    ) -> Result<(), EngineError> {
        let cpu_len = block_tables.first().map_or(0, |v| v.len());
        if cpu_len == self.gpu_block_table_len {
            return Ok(());
        }
        if self.gpu_block_tables.len() != block_tables.len() {
            self.gpu_block_tables = Vec::with_capacity(block_tables.len());
            for bt in block_tables {
                let sl = GpuBuffer::from_host(
                    &self.device,
                    self.device_pool.as_ref(),
                    self.pool_owner.with_class(PoolAllocationClass::BlockTable),
                    bt,
                )
                .map_err(|e| EngineError::backend(format!("bt upload: {e}")))?;
                self.gpu_block_tables.push(sl);
            }
        } else {
            for (gpu_bt, cpu_bt) in self.gpu_block_tables.iter_mut().zip(block_tables) {
                *gpu_bt = GpuBuffer::from_host(
                    &self.device,
                    self.device_pool.as_ref(),
                    self.pool_owner.with_class(PoolAllocationClass::BlockTable),
                    cpu_bt,
                )
                .map_err(|e| EngineError::backend(format!("bt upload: {e}")))?;
            }
        }
        self.gpu_block_table_len = cpu_len;
        Ok(())
    }
}
