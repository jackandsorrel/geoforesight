"""GeoForesight: future-geometry alignment on top of Spatial Forcing.

Package layout:
    extract_vggt_cache.py  -- offline VGGT feature/pointmap cache extraction (run once)
    build_rlds_index.py    -- exact RLDS trajectory -> cached episode mapping
    cache_dataset.py       -- mmap cache storage + reader used by training
    data_bridge.py         -- batch metadata, crop alignment, residual targets
    verify_cache.py        -- sanity checks on an extracted cache
    geo_head.py            -- (v4/v5) future-geometry reconstruction head
    future_tokens.py       -- (v4/v5) future-token utilities
"""
