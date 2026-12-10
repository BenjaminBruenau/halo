# The scorer image: Halo's trainer image (g++ 13.3, the judged environment) plus malloc-guard and librtplus in
# /opt/malloc_guard, and libclang for the static half of R+. 
# The task generator, the injector and the kernel eval runner (eval/run_kernel_eval.sh) run in it. 
# Build from the repository root:  docker build -t rtsafe-scorer:halo-1.3.1 competition/rtsafe/scorer
FROM halo:blackwell-1.3.1
COPY build_malloc_guard.sh build_hazard_hooks.sh /tmp/scorer/
COPY include/rtplus /tmp/scorer/include/rtplus
COPY rtplus /tmp/scorer/rtplus
RUN bash /tmp/scorer/build_malloc_guard.sh /opt/malloc_guard && rm -rf /tmp/scorer
RUN pip install --no-cache-dir libclang==18.1.1
ENV LD_LIBRARY_PATH=/opt/malloc_guard/lib
ENTRYPOINT []
