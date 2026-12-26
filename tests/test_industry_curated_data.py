"""The committed curated data must always load: this is the check a scheduled run's
pull request has to pass before anything reaches the page."""

from lab_industry.dataset import DATA_DIR, load_dataset

CURATED = DATA_DIR


def test_committed_curated_data_loads() -> None:
    dataset = load_dataset(CURATED)
    # Deals, compute and regulatory events arrive through the reviewed intake,
    # so they may be empty; the profiles and segments are the watch list.
    assert dataset.orgs and dataset.segments
    assert all(d.reviewed for d in dataset.deals)  # drafts never live here
