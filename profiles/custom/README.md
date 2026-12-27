# Custom profiles

The Termux controller asks for a profile name. Profiles are loaded from the Google Drive path configured by `DRIVE_PROFILE_DIR`.

- Enter `balanced` to load `balanced.json`.
- Leave the prompt empty to use `config/default.json` only.
- Create or edit JSON files directly in the Drive profile folder. Nested objects merge recursively over the base configuration.
- Runtime input/output/log/model paths are applied after the profile, so a profile cannot accidentally redirect the active job's source or destination.

Use `profiles/custom/balanced.json` as the editable template. Profiles are ordinary JSON; no preset values are locked.
