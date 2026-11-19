# Historical one-way joint GC trial

The maintained engine always uses one-way confirmation. See the
[collector notes](../../native/src/README.md) for the current behavior.
The revisions below record the Android arm64 Release/AOT trial.

| Revision | Experiment |
| --- | --- |
| `f8f6599d64c` | Dart posts a confirmation request and returns. Flax joins an eligible V8 major or attempts a deadline collection. |
| `88ee8962d2d` | Coalesce requests while a confirmation is pending. |
| `d52f02fc07c` | Preserve the separate [unlinkJoint fixture](../unlink_joint/README.md). |

The Android trial permitted at most one additional eligible Dart isolate in the
group. Persistent denial could postpone cycle reclamation. An early macOS test
build failed eight GC lifetime contracts with one-way enabled by default.
The staged control also increased both longest screen gaps in a matched
Pixel 4 comparison against the maintained engine at the time.
