# PRH-HDC v2.1 Unified Architecture

```text
SmolLM2-360M (frozen, offline only)
        |
        | static token embeddings / optional contextual extraction
        v
+-------------------------------+
| Shared Representation Map     |  (smollm_v2_map.npz, 100500 x 128)
| - vectors (source of truth)   |
| - PCA mean/components         |
| - metadata/splits/seeds       |
+---------------+---------------+
                |
      RepresentationCore (encode/nearest/compose)
                |
    +-----------+-----------+-------------------+------------------+
    |           |           |                   |                  |
 HDC Core   Grassmann    GRM-1 Core        Context/Memory     Sequence/Gen
 (RP/bind/  (bivector/   (nibble->4x4      (working/long-     (n-gram + HDC
  bundle/    wedge/       matrix, ctxA/B,   term/episodic/     trace, model-
  cleanup)   attention)   NIDs)             relations)         free decode)
    |           |           |                   |                  |
    +-----------+-----------+---------+---------+------------------+
                                      |
                               UnifiedRuntime
                         (model-free, CPU, no training)
```

Principle: one shared SmolLM-derived semantic representation; HDC/Grassmann/GRM are complementary compute forms over it. Runtime loads saved map only.