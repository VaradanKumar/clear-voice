# Driver Installation & Signing Policy (Planned — Milestones 5 & 8)

> **Status:** A transport-only KMDF source scaffold exists for Milestone 5. Do **not** install experimental drivers, enable Windows test-signing mode, or modify system default audio devices automatically.

> **Current toolchain:** the Windows 10.0.26100 WDK and KMDF 1.35 headers are installed.
> Visual Studio Community Native Desktop workload and the
> `WindowsKernelModeDriver10.0` MSBuild platform toolset are registered.
> An unsigned x64 `.sys` and signability-valid INF/CAT package are generated,
> but no signed release is produced and no driver is installed or loaded.

## Reference Study & Licensing Boundary

- Microsoft's `SYSVAD` / `WaveRT` sample in `Windows-driver-samples` is licensed under **MS-PL** (Microsoft Public License).
- Study SYSVAD purely as a technical reference. Do **not** copy or derive MS-PL code into ClearVoice without an explicit licensing review and approval against the project's permissive dependency policy.

## Production Signing Requirements (Milestone 8)

- Public Windows 11 x64 distribution requires an **EV Code Signing Certificate** and **Microsoft Hardware Dev Center attestation / WHQL signing**.
- Keeping the virtual driver minimal (pure WaveRT render-to-capture ring-buffer transport) ensures the `.sys` binary rarely changes after Milestone 5, avoiding frequent re-signing cycles.
