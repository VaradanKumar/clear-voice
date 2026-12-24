#include "ClearVoiceVirtualAudio.h"

const ULONG kClearVoiceTransportMagic = 'CVAV';

EXTERN_C
NTSTATUS
DriverEntry(
    PDRIVER_OBJECT driver_object,
    PUNICODE_STRING registry_path
) {
    WDF_DRIVER_CONFIG config;
    WDF_DRIVER_CONFIG_INIT(&config, ClearVoiceEvtDeviceAdd);
    config.DriverPoolTag = kClearVoiceTransportMagic;

    return WdfDriverCreate(
        driver_object,
        registry_path,
        WDF_NO_OBJECT_ATTRIBUTES,
        &config,
        WDF_NO_HANDLE);
}

NTSTATUS
ClearVoiceEvtDeviceAdd(
    WDFDRIVER,
    PWDFDEVICE_INIT device_init
) {
    WdfDeviceInitSetDeviceType(device_init, FILE_DEVICE_SOUND);

    WDF_OBJECT_ATTRIBUTES attributes;
    WDF_OBJECT_ATTRIBUTES_INIT_CONTEXT_TYPE(&attributes, CLEARVOICE_DEVICE_CONTEXT);
    attributes.EvtCleanupCallback = ClearVoiceEvtDeviceContextCleanup;

    WDFDEVICE device = nullptr;
    NTSTATUS status = WdfDeviceCreate(&device_init, &attributes, &device);
    if (!NT_SUCCESS(status)) {
        return status;
    }

    PCLEARVOICE_DEVICE_CONTEXT context = ClearVoiceGetDeviceContext(device);
    context->device = device;
    context->transport_magic = kClearVoiceTransportMagic;
    return STATUS_SUCCESS;
}

void
ClearVoiceEvtDeviceContextCleanup(
    WDFOBJECT object
) {
    UNREFERENCED_PARAMETER(object);
}
