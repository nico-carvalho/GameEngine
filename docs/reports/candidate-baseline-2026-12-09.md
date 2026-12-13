# Source baseline, 9 December 2026

The reviewed source extended `dev` at commit
`21c9a2313d9978d267b4969717ddb092dc634040`. A checkout of that commit
alone lacked the npm lockfile and several runtime modules. Capturing the
working tree made the review and subsequent comparisons reproducible.

The [source manifest](candidate-baseline-2026-12-09.manifest.json) lists
380 files before this report was added. Its SHA-256 digest is
`fc4fa806eeefde96fde7a10b4833f175bae1dbad00defe1199edd76821bb7b65`.
The inventory included Checkers, Strategy Atlas, UI assets, bundled defaults,
tests and the npm lockfile. It excluded tracked deletions and ignored output.
The [export tool](../../tools/prepare_source_export.py) uses the same file
selection policy for new snapshots.

## Baseline checks

The comparison used Windows, Python 3.12.13, Node.js 22.14.0 and npm 10.9.2.
Here, HEAD refers to the commit above.

| Check | Result |
|---|---|
| Clean HEAD `npm ci` | Exit 1, EUSAGE: package-lock.json absent; A01 reproduced |
| Candidate fresh `npm ci` | 39 packages installed |
| Candidate `npm run check:js` | 25 files passed |
| Candidate `npm test` | 52 passed, zero failed/skipped |
| Build-isolated wheel | Built successfully with downloaded build dependencies |
| Empty venv installation and `pip check` | Passed; no broken requirements |
| Installed wheel smoke outside checkout | All six game payloads, UI routes/assets, bundled/local/custom defaults and override errors passed |
| Installed module/asset resolution | Nine module paths inside scratch venv; all 259 runtime source/asset/default hashes match the manifest |

Wheel: `odin_game_ai-0.1.0-py3-none-any.whl`, SHA-256
`5a4f98ecbeace43285be776c7aa48ee229d0fc55929738936de6d4ce10e71533`.

See [validation](../VALIDATION.md) for subsequent checks.
