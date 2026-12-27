import sys
from scripts.colab_r4.r4d_driver_main import UTC as UTC, main  # noqa: F401
from scripts.colab_r4.r4d_panel_checks import PROMPTS, SAMPLING, apply_fragment_patch, check_common_validation, check_resumed_baseline, check_same_cloud_point, check_worker_exit, checked_restore_record, choose, extract, full_validation, interval_rate, pilot_ok, quality_observation, repetition, sample_health, sha, single_artifact, stream_lines, trim_cache, utc_now, verify_remote, write  # noqa: F401
if __name__ == "__main__": sys.exit(main())
