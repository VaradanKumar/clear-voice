#pragma once

#include <ntddk.h>
#include <wdf.h>

typedef struct _CLEARVOICE_DEVICE_CONTEXT {
    WDFDEVICE device;
    ULONG transport_magic;
} CLEARVOICE_DEVICE_CONTEXT, *PCLEARVOICE_DEVICE_CONTEXT;

WDF_DECLARE_CONTEXT_TYPE_WITH_NAME(CLEARVOICE_DEVICE_CONTEXT, ClearVoiceGetDeviceContext)

EXTERN_C DRIVER_INITIALIZE DriverEntry;
EVT_WDF_DRIVER_DEVICE_ADD ClearVoiceEvtDeviceAdd;
EVT_WDF_OBJECT_CONTEXT_CLEANUP ClearVoiceEvtDeviceContextCleanup;
