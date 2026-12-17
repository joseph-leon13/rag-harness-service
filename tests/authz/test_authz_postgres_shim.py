"""The temporary bridge from a VisibilityScope to the Postgres classification filter."""

from itertools import product

import pytest

from rag_harness_service.core.security.identity import Classification
from rag_harness_service.repositories.postgres.legacy_scope import (
    classifications_readable_by,
    refuse_attributes,
)
from tests.authzhelpers import scope_for

DEPARTMENTS = (frozenset(), frozenset({"a"}), frozenset({"a", "b"}))
REGIONS = (frozenset(), frozenset({"x"}))
TAGS = (frozenset(), frozenset({"legal-hold"}), frozenset({"legal-hold", "hr-only", "t0"}))


@pytest.mark.parametrize(
    ("clearance", "departments", "regions", "tags"),
    list(product(Classification, DEPARTMENTS, REGIONS, TAGS)),
)
def test_the_shim_reads_exactly_the_classifications_up_to_the_clearance(
    clearance: Classification, departments, regions, tags
) -> None:
    """A stored document has no attributes yet, so under a policy with department, region and
    tag rules the only thing that limits it is the classification ceiling."""
    scope = scope_for("t", clearance, departments=departments, regions=regions, tags=tags)
    assert classifications_readable_by(scope) == frozenset(
        c for c in Classification if c.rank <= clearance.rank
    )


@pytest.mark.parametrize(
    "attributes", [{"department": "a"}, {"region": "x"}, {"tags": frozenset({"t0"})}]
)
def test_refuse_attributes_raises_for_any_attribute(attributes) -> None:
    kwargs = {"department": None, "region": None, "tags": frozenset(), **attributes}
    with pytest.raises(ValueError, match="cannot store"):
        refuse_attributes("thing", **kwargs)


def test_refuse_attributes_accepts_an_attribute_less_record() -> None:
    refuse_attributes("thing", None, None, frozenset())
