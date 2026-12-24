# Virtual Audio Driver — Milestone 5 Source Scaffold

This directory contains an original, transport-only KMDF/PortCls build scaffold for a paired
WaveRT render/capture endpoint.

The driver contains no ClearVoice DSP, AI inference, or file/network access. It moves PCM bytes
between a virtual render endpoint and a virtual capture endpoint only.

## Current implementation boundary

The checked-in source is an original KMDF device-lifecycle scaffold. It is build metadata and an
INF template, not a working virtual endpoint:

- It does not create PortCls miniport/filter/topology objects.
- It does not implement WaveRT cyclical buffers or registration packets.
- It does not expose paired render/capture endpoints.
- It does not copy SYSVAD implementation code.
- It is never built or installed unless `CLEARVOICE_BUILD_DRIVER=ON` is explicit.

## Build policy

The driver is disabled by default. Building it requires a matched Windows SDK and Windows Driver
Kit. It is never installed or test-signed by CMake.

```powershell
cmake -S . -B build-driver -DCLEARVOICE_BUILD_DRIVER=ON
```

The Visual Studio project can be built in the WDK environment:

```text
driver\ClearVoiceVirtualAudio.vcxproj
```

## Verified build status

The Release x64 project compiles with `WindowsKernelModeDriver10.0` and produces
`ClearVoiceVirtualAudio.sys`. The INF and package pass `inf2cat` signability validation
and generate `clearvoicevirtualaudio.cat`.

The package is unsigned. It is not test-signed, installed, loaded, or enabled.
