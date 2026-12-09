//! KV blocks of a session: allocation on demand and release.

use crate::native::inner::BackendInner;
use kapsl_engine_api::EngineError;
use std::sync::atomic::Ordering;

impl BackendInner {
    // ── Block management ─────────────────────────────────────────────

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
        if block_tables[0].len() <= logical {
            let cap = self.pool_cap.load(Ordering::Relaxed);
            if self.allocated_blocks + num_layers > cap {
                return Err(EngineError::backend(format!(
                    "KV block quota exceeded: {}/{} blocks used",
                    self.allocated_blocks, cap,
                )));
            }
            for l in 0..num_layers {
                let phys = self
                    .block_pool
                    .alloc_block()
                    .map_err(|e| EngineError::backend(format!("block alloc: {e}")))?;
                block_tables[l].push(phys as i32);
                self.allocated_blocks += 1;
            }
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
}
