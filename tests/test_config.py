from jobfit import config


def test_paths_live_under_data_dir():
    for path in (config.RAW_DIR, config.INTERIM_DIR, config.PROCESSED_DIR):
        assert config.DATA_DIR in path.parents
