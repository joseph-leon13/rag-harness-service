# tiny fixture

Written by `evals/synthetic/generator.py` (`write_dataset(generate(cfg), dir)`), never by hand:

    GenConfig(seed=7, entities_per_tenant=10, twin_pairs_per_tenant=1, attributes_per_entity=2,
              hidden_per_tenant=2, reclassified_per_tenant=2, deleted_per_tenant=2,
              per_tag_per_split=1)

20 documents, 40 facts, 18 questions (nine tags x two splits), 8 lifecycle events, two tenants
(`alpha`, `beta`). The manifest records the config and the sha256 of every file. Regenerate with
the same command if the generator's format changes; the loader tests derive their expectations
from the files, not from literals.
