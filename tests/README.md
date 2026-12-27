# Worker tests

The Termux bootstrap runs `python -m unittest discover -s tests -v` in Colab before processing any video. Tests cover configuration validation, nested profile merging, aspect-ratio preservation, scene-cut handling, and neutral image-filter settings.


## SQLite queue tests

Run from the repository root:

```bash
python -m unittest discover -s tests -v
```

The queue tests use temporary local/Drive paths and cover FIFO claiming, ordering, removal, retry, pause state, and restoring the local database from a Drive backup. They do not require a Colab GPU.
