"""Optional OpenCL forward compositing. No changes to the host's default device."""

import os
import threading

import numpy as np

# One work group owns a screen tile. Queue order is stable for equal depth.
# All lanes must hit every barrier even on a partial right/bottom tile.
SOURCE = r"""
__kernel void composite(
    __global const float *p, __global const int *offsets, __global const int *ids,
    __global float *out, int width, int height, float br, float bg, float bb,
    float cutoff, float stop)
{
    const int x=get_global_id(0), y=get_global_id(1);
    const int lane=get_local_id(1)*get_local_size(0)+get_local_id(0);
    const int tile=get_group_id(1)*get_num_groups(0)+get_group_id(0);
    const int end=offsets[tile+1];
    __local float4 ellipse[64], color[64];
    __local float yy[64];
    float3 value=(float3)(0.f);
    float T=1.f;
    for(int start=offsets[tile]; start<end; start+=64){
        const int count=min(64,end-start);
        if(lane<count){
            const int addr=9*ids[start+lane];
            ellipse[lane]=vload4(0,p+addr);
            yy[lane]=p[addr+4];
            color[lane]=vload4(0,p+addr+5);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for(int j=0; j<count && T>=stop; ++j){
            const float4 e=ellipse[j];
            float dx=(x+.5f)-e.x, dy=(y+.5f)-e.y;
            float power=.5f*yy[j]*dy*dy + dx*(e.w*dy + .5f*e.z*dx);
            if(power>5.55f) continue;  // -log(1/255), rounded up
            const float4 c=color[j];
            float a=min(.99f,c.x*exp(-power));
            if(a<cutoff) continue;
            value+=T*a*c.yzw;
            T*=1.f-a;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(x<width && y<height) vstore3(value+T*(float3)(br,bg,bb),0,out+3*(width*y+x));
}
"""


def devices():
    try:
        import pyopencl as cl
    except ImportError as e:
        raise RuntimeError("GPU rendering requires scripts/gpu.txt and an OpenCL driver.") from e
    try:
        return [
            d for p in cl.get_platforms() for d in p.get_devices(device_type=cl.device_type.GPU)
        ]
    except cl.Error as e:
        raise RuntimeError(f"Cannot list OpenCL GPUs. Check the installed driver. {e}") from e


class Compositor:
    """Cache scratch buffers per device. Serialize access to the single queue."""

    def __init__(self, device, tile):
        pool = devices()
        if device == "gpu":
            index = max(range(len(pool)), key=lambda i: pool[i].max_compute_units, default=-1)
        elif device.startswith("gpu:") and device[4:].isdigit():
            index = int(device[4:])
        else:
            raise ValueError("Use cpu, gpu or gpu:INDEX")
        if not 0 <= index < len(pool):
            raise RuntimeError("No matching OpenCL GPU. Use cpu or check the driver.")
        import pyopencl as cl

        self.cl = cl
        target = pool[index]
        self.name = f"{target.name.strip()} / {target.driver_version}"
        if target.max_work_group_size < tile * tile or tile * tile < 64:
            raise RuntimeError("This GPU does not support the selected tile size.")
        self.context = cl.Context([target])
        self.queue = cl.CommandQueue(self.context)
        self.tile = tile
        self.lock = threading.Lock()
        self.memory = {}
        # Keep compilation caches under the user's chosen writable work directory.
        from runtime import native
        from pathlib import Path

        cache = native(Path(os.getenv("GS_WORKDIR", ".")) / ".gs-cache" / "opencl")
        cache.mkdir(exist_ok=True, parents=True)
        try:
            self.kernel = cl.Program(self.context, SOURCE).build(cache_dir=str(cache)).composite
        except cl.Error as e:
            raise RuntimeError(f"OpenCL kernel could not be built on {self.name}. {e}") from e

    def _buffer(self, key, data):
        cl = self.cl
        mem = self.memory.get(key)
        if mem is None or mem.size < data.nbytes:
            mode = cl.mem_flags.WRITE_ONLY if key == "out" else cl.mem_flags.READ_ONLY
            mem = cl.Buffer(self.context, mode, max(64, data.nbytes))
            self.memory[key] = mem
        if key != "out":
            cl.enqueue_copy(self.queue, mem, data, is_blocking=False)
        return mem

    def draw(self, p, offsets, ids, w, h, bg, cutoff, stop):
        if not len(ids):
            return np.broadcast_to(bg, (h, w, 3)).copy()
        if p.dtype != np.float32 or not p.flags.c_contiguous:
            raise ValueError("OpenCL expects contiguous float32 projections")
        t = self.tile
        num = ((w + t - 1) // t * t, (h + t - 1) // t * t)
        img = np.empty((h, w, 3), np.float32)
        with self.lock:
            off = offsets.astype(np.int32)
            output = self._buffer("out", img)
            self.kernel(
                self.queue,
                num,
                (t, t),
                self._buffer("p", p),
                self._buffer("off", off),
                self._buffer("ids", ids),
                output,
                np.int32(w),
                np.int32(h),
                *map(np.float32, (*bg, cutoff, stop)),
            )
            self.cl.enqueue_copy(self.queue, img, output, is_blocking=True)
        return img
