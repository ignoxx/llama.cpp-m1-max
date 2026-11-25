#import "ggml-metal-ane.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <stdatomic.h>
#import <mach/mach_time.h>

#include "ggml-impl.h"

// the private classes of AppleNeuralEngine.framework
static Class g_desc, g_imm, g_req, g_aio;
static atomic_int g_n_loaded;

static const unsigned ANE_QOS = 0x21; // user-interactive (0x15 default measured the same)

bool ggml_metal_ane_available(void) {
    static int state = -1;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        state = 0;
        if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) {
            GGML_LOG_WARN("%s: AppleNeuralEngine.framework not found\n", __func__);
            return;
        }
        g_desc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        g_imm  = NSClassFromString(@"_ANEInMemoryModel");
        g_req  = NSClassFromString(@"_ANERequest");
        g_aio  = NSClassFromString(@"_ANEIOSurfaceObject");
        state = g_desc && g_imm && g_req && g_aio;
        if (!state) {
            GGML_LOG_WARN("%s: ANE private classes not found\n", __func__);
        }
    });
    return state == 1;
}

int ggml_metal_ane_n_loaded(void) {
    return atomic_load(&g_n_loaded);
}

struct ggml_metal_ane_prog {
    id model;
    id request;
    NSString * tmp_dir;

    int n_in;
    int n_out;

    IOSurfaceRef   surf[GGML_METAL_ANE_MAX_IN + GGML_METAL_ANE_MAX_OUT];
    void *         ptr [GGML_METAL_ANE_MAX_IN + GGML_METAL_ANE_MAX_OUT];
    id<MTLBuffer>  buf [GGML_METAL_ANE_MAX_IN + GGML_METAL_ANE_MAX_OUT];
};

// IOSurface of at least bytes, page-rounded so it can back a no-copy MTLBuffer
static IOSurfaceRef ane_surface(size_t bytes) {
    const size_t sz = (bytes + 16383) & ~(size_t) 16383;
    return IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id) kIOSurfaceWidth: @(sz), (id) kIOSurfaceHeight: @1, (id) kIOSurfaceBytesPerElement: @1,
        (id) kIOSurfaceBytesPerRow: @(sz), (id) kIOSurfaceAllocSize: @(sz), (id) kIOSurfacePixelFormat: @0});
}

// weight file of the program: a 64-byte file header, then per tensor a 64-byte header (magic, size, data offset)
// followed by its fp16 data, each tensor 64-byte aligned. Tensors: w_0, b_0, w_1, b_1, ... (zero biases)
static NSData * ane_weight_blob(int n_out, const int * n, const int * kw, const uint16_t * const * w, uint64_t * offs) {
    size_t total = 64;
    for (int j = 0; j < n_out; ++j) {
        total += 64 + (((size_t) n[j]*kw[j]*2 + 63) & ~(size_t) 63);
        total += 64 + (((size_t) n[j]*2 + 63) & ~(size_t) 63);
    }
    NSMutableData * blob = [NSMutableData dataWithLength:total];
    uint8_t * p = blob.mutableBytes;
    *(uint32_t *) (p + 0) = 2*n_out;
    *(uint32_t *) (p + 4) = 2;
    size_t o = 64;
    for (int j = 0; j < n_out; ++j) {
        for (int t = 0; t < 2; ++t) {
            const size_t bytes = t == 0 ? (size_t) n[j]*kw[j]*2 : (size_t) n[j]*2;
            offs[2*j + t] = o;
            *(uint32_t *) (p + o +  0) = 0xDEADBEEF;
            *(uint32_t *) (p + o +  4) = 1;
            *(uint64_t *) (p + o +  8) = bytes;
            *(uint64_t *) (p + o + 16) = o + 64;
            if (t == 0) {
                memcpy(p + o + 64, w[j], bytes);
            }
            o += 64 + ((bytes + 63) & ~(size_t) 63);
        }
    }
    return blob;
}

static NSString * ane_mil(int n_tok, int n_in, const int * k, int n_out, const int * n, const int * in_idx, const uint64_t * offs) {
    NSMutableString * s = [NSMutableString string];
    [s appendString:@"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3605.1.1\"}, {\"coremlc-version\", \"3600.25.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n    func main<ios18>("];
    for (int i = 0; i < n_in; ++i) {
        [s appendFormat:@"%@tensor<fp16, [%d, %d]> x%d", i ? @", " : @"", n_tok, k[i], i];
    }
    [s appendString:@") {\n"];
    for (int j = 0; j < n_out; ++j) {
        const int kj = k[in_idx[j]];
        [s appendFormat:@"            tensor<fp16, [%d, %d]> w%d = const()[name = string(\"w%d\"), val = tensor<fp16, [%d, %d]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n",
            n[j], kj, j, j, n[j], kj, (unsigned long long) offs[2*j]];
        [s appendFormat:@"            tensor<fp16, [%d]> b%d = const()[name = string(\"b%d\"), val = tensor<fp16, [%d]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu)))];\n",
            n[j], j, j, n[j], (unsigned long long) offs[2*j + 1]];
        [s appendFormat:@"            tensor<fp16, [%d, %d]> y%d = linear(bias = b%d, weight = w%d, x = x%d)[name = string(\"y%d\")];\n",
            n_tok, n[j], j, j, j, in_idx[j], j];
    }
    [s appendString:@"        } -> ("];
    for (int j = 0; j < n_out; ++j) {
        [s appendFormat:@"%@y%d", j ? @", " : @"", j];
    }
    [s appendString:@");\n}\n"];
    return s;
}

ggml_metal_ane_prog_t ggml_metal_ane_prog_init(
        void * mtl_device, int n_tok,
        int n_in,  const int * k,
        int n_out, const int * n, const int * in_idx, const uint16_t * const * w) {
    if (!ggml_metal_ane_available() || n_in < 1 || n_in > GGML_METAL_ANE_MAX_IN || n_out < 1 || n_out > GGML_METAL_ANE_MAX_OUT) {
        return NULL;
    }

    @autoreleasepool {
        int kw[GGML_METAL_ANE_MAX_OUT];
        for (int j = 0; j < n_out; ++j) {
            kw[j] = k[in_idx[j]];
        }

        uint64_t offs[2*GGML_METAL_ANE_MAX_OUT];
        NSData * blob = ane_weight_blob(n_out, n, kw, w, offs);
        NSData * mil  = [ane_mil(n_tok, n_in, k, n_out, n, in_idx, offs) dataUsingEncoding:NSUTF8StringEncoding];

        NSDictionary * wd = @{@"@model_path/weights/weight.bin": @{@"offset": @64, @"data": blob}};
        id desc  = ((id (*)(Class, SEL, id, id, id)) objc_msgSend)(g_desc, @selector(modelWithMILText:weights:optionsPlist:), mil, wd, nil);
        id model = desc ? ((id (*)(Class, SEL, id)) objc_msgSend)(g_imm, @selector(inMemoryModelWithDescriptor:), desc) : nil;
        if (!model) {
            GGML_LOG_ERROR("%s: failed to create the ANE model\n", __func__);
            return NULL;
        }

        // the compiler reads the program from a temp dir named after the model hash
        NSString * hex = ((id (*)(id, SEL)) objc_msgSend)(model, @selector(hexStringIdentifier));
        NSString * tmp = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
        NSFileManager * fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[tmp stringByAppendingPathComponent:@"weights"] withIntermediateDirectories:YES attributes:nil error:nil];
        [mil  writeToFile:[tmp stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        [blob writeToFile:[tmp stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

        NSError * err = nil;
        BOOL ok = ((BOOL (*)(id, SEL, unsigned, id, NSError **)) objc_msgSend)(model, @selector(compileWithQoS:options:error:), ANE_QOS, @{}, &err);
        if (ok) {
            ok = ((BOOL (*)(id, SEL, unsigned, id, NSError **)) objc_msgSend)(model, @selector(loadWithQoS:options:error:), ANE_QOS, @{}, &err);
        }
        [fm removeItemAtPath:tmp error:nil];
        if (!ok) {
            GGML_LOG_ERROR("%s: ANE compile/load failed (%d programs loaded): %s\n", __func__, ggml_metal_ane_n_loaded(), err.description.UTF8String);
            return NULL;
        }
        atomic_fetch_add(&g_n_loaded, 1);

        ggml_metal_ane_prog_t prog = calloc(1, sizeof(struct ggml_metal_ane_prog));
        prog->model = [model retain];
        prog->n_in  = n_in;
        prog->n_out = n_out;

        id<MTLDevice> device = (id<MTLDevice>) mtl_device;
        NSMutableArray * ins  = [NSMutableArray array];
        NSMutableArray * outs = [NSMutableArray array];
        NSMutableArray * iidx = [NSMutableArray array];
        NSMutableArray * oidx = [NSMutableArray array];
        for (int s = 0; s < n_in + n_out; ++s) {
            const size_t bytes = (size_t) n_tok*(s < n_in ? k[s] : n[s - n_in])*2;
            prog->surf[s] = ane_surface(bytes);
            IOSurfaceLock(prog->surf[s], 0, NULL);
            prog->ptr[s] = IOSurfaceGetBaseAddress(prog->surf[s]);
            IOSurfaceUnlock(prog->surf[s], 0, NULL);
            if (device) {
                prog->buf[s] = [device newBufferWithBytesNoCopy:prog->ptr[s] length:IOSurfaceGetAllocSize(prog->surf[s])
                                                        options:MTLResourceStorageModeShared deallocator:nil];
            }
            id obj = ((id (*)(Class, SEL, IOSurfaceRef)) objc_msgSend)(g_aio, @selector(objectWithIOSurface:), prog->surf[s]);
            if (s < n_in) { [ins addObject:obj];  [iidx addObject:@(s)]; }
            else          { [outs addObject:obj]; [oidx addObject:@(s - n_in)]; }
        }
        prog->request = [((id (*)(Class, SEL, id, id, id, id, id, id, id)) objc_msgSend)(g_req,
                @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
                ins, iidx, outs, oidx, nil, nil, @0) retain];

        return prog;
    }
}

void ggml_metal_ane_prog_free(ggml_metal_ane_prog_t prog) {
    if (!prog) {
        return;
    }
    @autoreleasepool {
        NSError * err = nil;
        ((BOOL (*)(id, SEL, unsigned, NSError **)) objc_msgSend)(prog->model, @selector(unloadWithQoS:error:), ANE_QOS, &err);
        atomic_fetch_sub(&g_n_loaded, 1);
        [prog->request release];
        [prog->model release];
        for (int s = 0; s < prog->n_in + prog->n_out; ++s) {
            [prog->buf[s] release];
            CFRelease(prog->surf[s]);
        }
    }
    free(prog);
}

void * ggml_metal_ane_prog_in_buf (ggml_metal_ane_prog_t prog, int i) { return (__bridge void *) prog->buf[i]; }
void * ggml_metal_ane_prog_out_buf(ggml_metal_ane_prog_t prog, int j) { return (__bridge void *) prog->buf[prog->n_in + j]; }

uint16_t * ggml_metal_ane_prog_in_ptr (ggml_metal_ane_prog_t prog, int i) { return prog->ptr[i]; }
uint16_t * ggml_metal_ane_prog_out_ptr(ggml_metal_ane_prog_t prog, int j) { return prog->ptr[prog->n_in + j]; }

bool ggml_metal_ane_prog_eval(ggml_metal_ane_prog_t prog) {
    @autoreleasepool {
        NSError * err = nil;
        const BOOL ok = ((BOOL (*)(id, SEL, unsigned, id, id, NSError **)) objc_msgSend)(prog->model,
                @selector(evaluateWithQoS:options:request:error:), ANE_QOS, @{}, prog->request, &err);
        if (!ok) {
            GGML_LOG_ERROR("%s: ANE eval failed: %s\n", __func__, err.description.UTF8String);
        }
        return ok;
    }
}

static atomic_bool g_failed;

bool ggml_metal_ane_failed(void) {
    return atomic_exchange(&g_failed, false);
}

void * ggml_metal_ane_event_new(void * mtl_device) {
    id<MTLDevice> device = (id<MTLDevice>) mtl_device;
    return (void *) [device newSharedEvent];
}

void ggml_metal_ane_event_free(void * event) {
    [(id<MTLSharedEvent>) event release];
}

// ANE runs are serialized by the driver anyway; one queue keeps them in order
static dispatch_queue_t ane_queue(void) {
    static dispatch_queue_t q;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        q = dispatch_queue_create("ggml.metal.ane", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
    });
    return q;
}

// keep-warm: the ANE drops its clocks within milliseconds of idling (M1 Max: a 512-token layer program takes 3.3 ms
// back to back but 9.3 ms after 10 ms idle), and the model calls it every few tens of ms. While ANE work is expected,
// a tiny program runs on the same serial queue between the real runs (a real run waits behind at most one, ~0.2 ms)
static const double ANE_WARM_MS = 50.0; // keep warm this long after the last real run or keep-warm request

static atomic_bool     g_warm_running;
static _Atomic double  g_warm_until; // ms (mach time)

static double ane_now_ms(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) {
        mach_timebase_info(&tb);
    }
    return (double) mach_absolute_time()*tb.numer/tb.denom/1e6;
}

static ggml_metal_ane_prog_t ane_tiny_prog(void) {
    static ggml_metal_ane_prog_t prog;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        const int k[1] = {256}, n[1] = {256}, in[1] = {0};
        uint16_t * w = calloc(256*256, sizeof(uint16_t));
        prog = ggml_metal_ane_prog_init(NULL, 64, 1, k, 1, n, in, (const uint16_t * const *) &w);
        free(w);
    });
    return prog;
}

static void ane_warm_step(void) {
    ggml_metal_ane_prog_t tiny = ane_tiny_prog();
    if (!tiny || ane_now_ms() > atomic_load(&g_warm_until)) {
        atomic_store(&g_warm_running, false);
        return;
    }
    ggml_metal_ane_prog_eval(tiny);
    dispatch_async(ane_queue(), ^{ ane_warm_step(); });
}

static void ane_keep_warm(void) {
    if (getenv("GGML_ANE_NO_WARM")) {
        return;
    }
    atomic_store(&g_warm_until, ane_now_ms() + ANE_WARM_MS);
    if (!atomic_exchange(&g_warm_running, true)) {
        dispatch_async(ane_queue(), ^{ ane_warm_step(); });
    }
}

void ggml_metal_ane_warm(void) {
    ane_keep_warm();
}

static MTLSharedEventListener * ane_listener(void) {
    static MTLSharedEventListener * l;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        l = [[MTLSharedEventListener alloc] initWithDispatchQueue:ane_queue()];
    });
    return l;
}

// raise the event to value unless it is already there (signaled values only move forward)
static void ane_signal_at_least(id<MTLSharedEvent> ev, uint64_t value) {
    @synchronized (ev) {
        if (ev.signaledValue < value) {
            ev.signaledValue = value;
        }
    }
}

// the watchdog listens on its own queue: a stuck ANE call must not delay it
static MTLSharedEventListener * ane_watchdog_listener(void) {
    static MTLSharedEventListener * l;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        l = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("ggml.metal.ane.watchdog", DISPATCH_QUEUE_SERIAL)];
    });
    return l;
}

void ggml_metal_ane_encode_run(void * cmd_buf, void * event, uint64_t value, ggml_metal_ane_prog_t prog, ggml_metal_ane_prog_t next, int timeout_ms) {
    static int prefetch = -1;
    if (prefetch < 0) {
        prefetch = !getenv("GGML_ANE_NO_PREFETCH");
    }
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>) cmd_buf;
    id<MTLSharedEvent>   ev = (id<MTLSharedEvent>) event;

    [cb encodeSignalEvent:ev value:value];

    [ev notifyListener:ane_listener() atValue:value block:^(id<MTLSharedEvent> e, uint64_t v) {
        GGML_UNUSED(v);
        if (e.signaledValue >= value + 1) {
            return; // the watchdog already released the GPU
        }
        if (!ggml_metal_ane_prog_eval(prog)) {
            atomic_store(&g_failed, true);
        }
        ane_signal_at_least(e, value + 1);
        if (prefetch && next) {
            ggml_metal_ane_prog_eval(next); // pre-run on stale inputs, see ggml_metal_ane_encode_run
        } else {
            ane_keep_warm();
        }
    }];

    // watchdog: counted from the GPU reaching value
    [ev notifyListener:ane_watchdog_listener() atValue:value block:^(id<MTLSharedEvent> e, uint64_t v) {
        GGML_UNUSED(v);
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t) timeout_ms*NSEC_PER_MSEC), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
            if (e.signaledValue < value + 1) {
                GGML_LOG_ERROR("%s: ANE run at %llu timed out after %d ms, releasing the GPU\n", __func__, (unsigned long long) value, timeout_ms);
                atomic_store(&g_failed, true);
                ane_signal_at_least(e, value + 1);
            }
        });
    }];
}

void ggml_metal_ane_encode_wait(void * cmd_buf, void * event, uint64_t value) {
    [(id<MTLCommandBuffer>) cmd_buf encodeWaitForEvent:(id<MTLSharedEvent>) event value:value + 1];
}
