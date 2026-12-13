"""Consumer contract for the independently published RDMA diagnostic image."""

from sparkrun.api.setup import DEFAULT_RDMA_TEST_IMAGE
from sparkrun.utils.images import parse_image_ref


def test_default_image_uses_the_standalone_project_package():
    assert parse_image_ref(DEFAULT_RDMA_TEST_IMAGE).repository == "ghcr.io/spark-arena/sparkrun-rdma-test"


def test_default_image_is_versioned_not_latest():
    reference = parse_image_ref(DEFAULT_RDMA_TEST_IMAGE)
    assert reference.digest or (reference.tag and reference.tag != "latest")
