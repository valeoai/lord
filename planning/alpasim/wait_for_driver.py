#!/usr/bin/env python
"""Wait until the driver answers get_version, i.e. has loaded its checkpoint.

    python wait_for_driver.py localhost:9000 <pid of the driver>
"""
import os
import sys
import time

import grpc
from alpasim_grpc.v0 import common_pb2, egodriver_pb2_grpc

address, pid, timeout = sys.argv[1], int(sys.argv[2]), 900.0
start = time.time()
error = "no attempt yet"
with grpc.insecure_channel(address) as channel:
    stub = egodriver_pb2_grpc.EgodriverServiceStub(channel)
    while time.time() - start < timeout:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            sys.exit(f"driver process {pid} exited before becoming ready")
        try:
            stub.get_version(common_pb2.Empty(), timeout=10)
            print(f"driver ready after {time.time() - start:.0f}s", flush=True)
            sys.exit(0)
        except grpc.RpcError as exc:
            error = f"{exc.code().name}: {exc.details()}"
        time.sleep(5)
sys.exit(f"driver at {address} not ready after {timeout:.0f}s ({error})")
