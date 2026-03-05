import os
import sys
import json
import asyncio
import subprocess
import heapq
from typing import List, Tuple, Optional,Any
from dataclasses import dataclass
from vllm.logger import init_logger


logger = init_logger(__name__)
class VLLMInstance:
    def __init__(self, 
                 instance_type: str, 
                 device_id: int, 
                 host: str, 
                 port: int, 
                 model_path: str,
                 kv_port: int,
                 engine_id: int,
                 rank: int,
                 instance_type_class: Any):  
        self.instance_type = instance_type
        self.device_id = device_id
        self.host = host
        self.port = port
        self.model_path = model_path
        self.process: Optional[subprocess.Popen] = None
        
        # 构建 KV Transfer Config
        # 根据 instance_type 决定 role
        kv_role = "kv_producer" if instance_type == instance_type_class.PREFILL else "kv_consumer"
        
        self.kv_config = {
            "kv_connector": "MooncakeConnectorV1",
            "kv_buffer_device": "npu",
            "kv_role": kv_role,
            "kv_parallel_size": 1,
            "kv_port": str(kv_port),
            "engine_id": str(engine_id),
            "kv_rank": rank,
            "kv_connector_module_path": "vllm_ascend.distributed.mooncake_connector",
            "kv_connector_extra_config": {
                "prefill": {"dp_size": 1, "tp_size": 1},
                "decode": {"dp_size": 1, "tp_size": 1}
            }
        }

    def start(self):
        env = os.environ.copy()
        # 设置 NPU 可见设备
        env["ASCEND_RT_VISIBLE_DEVICES"] = str(self.device_id)
        
        cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.model_path,
            "--host", self.host,
            "--port", str(self.port),
            "--tensor-parallel-size", "1",
            "--seed", "1024",
            "--max-model-len", "2000",
            "--max-num-batched-tokens", "2000",
            "--trust-remote-code",
            "--enforce-eager",
            "--gpu-memory-utilization", "0.8",
            "--load-format","dummy",
            "--kv-transfer-config", json.dumps(self.kv_config)
        ]
        
        logger.info(f"Starting {self.instance_type} on Device {self.device_id} Port {self.port}...")
        logger.info(f"Command: {' '.join(cmd)}")
        
        # 启动子进程，将 stdout/stderr 输出到当前控制台，也可以重定向到文件
        self.process = subprocess.Popen(cmd, env=env, stdout=sys.stdout, stderr=sys.stderr)

    def stop(self):
        if self.process:
            logger.info(f"Stopping instance on port {self.port}...")
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()

class ClusterManager:
    def __init__(self, args,instance_type_class):
        self.args = args
        self.InstanceType = instance_type_class
        self.available_devices = list(args.visible_devices) # Copy e.g., [0, 1, 2, 3]
        self.used_devices = set()
        self.instances: List[VLLMInstance] = []
        
        # 端口分配计数器
        self.next_prefill_port = 8100
        self.next_decode_port = 8200
        self.next_kv_port = 20001
        self.next_engine_id = 0
        
        self.lock = asyncio.Lock()
        self.scaling_task = None

    def allocate_resources(self) -> Tuple[int, int, int, int]:
        """分配: device_id, port, kv_port, engine_id"""
        if not self.available_devices:
            raise ResourceWarning("No available devices to scale out!")
        
        device_id = self.available_devices.pop(0)
        self.used_devices.add(device_id)
        
        kv_port = self.next_kv_port
        self.next_kv_port += 1
        
        engine_id = self.next_engine_id
        self.next_engine_id += 1
        
        return device_id, kv_port, engine_id

    def spawn_instance(self, instance_type: str) -> VLLMInstance:
        """创建并启动一个新实例"""
        try:
            device_id, kv_port, engine_id = self.allocate_resources()
        except ResourceWarning as e:
            logger.warning(str(e))
            return None

        port = 0
        if instance_type == self.InstanceType.PREFILL:
            port = self.next_prefill_port
            self.next_prefill_port += 1
        else:
            port = self.next_decode_port
            self.next_decode_port += 1

        instance = VLLMInstance(
            instance_type=instance_type,
            device_id=device_id,
            host="127.0.0.1",
            port=port,
            model_path=self.args.model_path,
            kv_port=kv_port,
            engine_id=engine_id,
            rank=0,
            instance_type_class=self.InstanceType
        )
        instance.start()
        self.instances.append(instance)
        return instance

    async def start_initial_cluster(self):
        """启动初始的 1P 1D"""
        from load_balance_proxy_server_example import ServerState
        logger.info("Initializing cluster: Starting 1 Prefill and 1 Decode instance...")
        p_inst = self.spawn_instance(self.InstanceType.PREFILL)
        d_inst = self.spawn_instance(self.InstanceType.DECODE)
        
        if not p_inst or not d_inst:
            logger.error("Failed to start initial cluster due to insufficient resources.")
            sys.exit(1)
            
        p_server = ServerState(p_inst.host, p_inst.port)
        d_server = ServerState(d_inst.host, d_inst.port)
        
        return [p_server], [d_server]

    def set_instance_status(self, proxy_state, instance_type: str, server: Any, status: str):
        """
        管理实例逻辑状态：
        - stopping: 从负载均衡堆中移除，不再接收新请求。
        - working: 重新加入负载均衡堆。
        """
        server.status = status
        
        if instance_type == self.InstanceType.PREFILL:
            target_heap = proxy_state.prefiller_heap
            all_instances = proxy_state.prefillers
            priority_func = lambda s: s.active_tokens + s.active_kv_cache * 0.3
        else:
            target_heap = proxy_state.decoder_heap
            all_instances = proxy_state.decoders
            priority_func = lambda s: s.active_tokens

        if status == "stopping":
            # 重建 heap，过滤掉被标记为 stopping 的实例
            new_heap = [item for item in target_heap if item[2] != server]
            heapq.heapify(new_heap)
            
            if instance_type == self.InstanceType.PREFILL:
                proxy_state.prefiller_heap = new_heap
            else:
                proxy_state.decoder_heap = new_heap
            logger.info(f"Instance {server} marked as STOPPING. Removed from dispatch queue.")

        elif status == "working":
            in_heap = any(item[2] == server for item in target_heap)
            if not in_heap:
                try:
                    current_idx = all_instances.index(server)
                    heapq.heappush(target_heap, (priority_func(server), current_idx, server))
                    logger.info(f"Instance {server} resurrected to WORKING status.")
                except ValueError:
                    logger.error(f"Cannot resurrect {server}: not found in proxy instance list.")

    # --- [迁移后的方法 2] ---
    async def remove_instance_permanently(self, proxy_state, instance_type: str, server: Any):
        """
        物理销毁实例：
        1. 关闭 HTTP 客户端连接。
        2. 从 ProxyState 的列表和堆中彻底移除。
        3. 杀死 vLLM 进程并回收 Device ID。
        """
        logger.info(f"Permanently removing {instance_type} instance {server}...")
        
        # 1. 关闭连接
        await server.client.aclose()
        
        # 2. 从 ProxyState 路由中移除
        if instance_type == self.InstanceType.PREFILL:
            proxy_state.remove_prefillers([server])
        else:
            proxy_state.remove_decoders([server])
            
        # 3. 杀死进程并回收 NPU 资源
        self._kill_process_by_port(server.port)

    # --- 更新后的 monitor_and_scale ---
    async def monitor_and_scale(self, proxy_state):
        from load_balance_proxy_server_example import ServerState
        logger.info("Auto-scaling monitor started.")
        
        prefill_min_threshold = self.args.prefill_threshold * 0.3
        decode_min_threshold = self.args.decode_threshold * 0.3
        
        while True:
            try:
                await asyncio.sleep(5) 
                if not proxy_state: continue

                # 1. 清理阶段：使用 self.remove_instance_permanently
                for server in list(proxy_state.prefillers):
                    if server.status == "stopping" and server.active_tokens <= 0.1:
                        await self.remove_instance_permanently(proxy_state, self.InstanceType.PREFILL, server)

                for server in list(proxy_state.decoders):
                    if server.status == "stopping" and server.active_tokens <= 0.1:
                        await self.remove_instance_permanently(proxy_state, self.InstanceType.DECODE, server)

                # 2. 监控阶段：使用 self.set_instance_status
                # ... (以 Decode 逻辑为例)
                working_decoders = [d for d in proxy_state.decoders if d.status == "working"]
                stopping_decoders = [d for d in proxy_state.decoders if d.status == "stopping"]

                if working_decoders:
                    avg_load = sum(d.active_tokens for d in working_decoders) / len(working_decoders)
                    
                    if avg_load > self.args.decode_threshold:
                        if stopping_decoders:
                            # 扩容时复活正在停止的实例
                            self.set_instance_status(proxy_state, self.InstanceType.DECODE, stopping_decoders[0], "working")
                        elif self.available_devices:
                            # 真正的硬件扩容
                            async with self.lock:
                                new_inst = self.spawn_instance(self.InstanceType.DECODE)
                                if new_inst:
                                    await proxy_state.add_instances(self.InstanceType.DECODE, [ServerState(new_inst.host, new_inst.port)])
                    
                    elif all(d.active_tokens < decode_min_threshold for d in working_decoders) and len(working_decoders) > 1:
                        # 缩容时标记为停止
                        victim = min(working_decoders, key=lambda d: d.active_tokens)
                        self.set_instance_status(proxy_state, self.InstanceType.DECODE, victim, "stopping")

            except Exception as e:
                logger.error(f"Error in monitor_and_scale loop: {e}")

    # --- [NEW] 辅助方法: 根据端口杀进程并回收资源 ---
    def _kill_process_by_port(self, port: int):
        target_inst = None
        for inst in self.instances:
            if inst.port == port:
                target_inst = inst
                break
        
        if target_inst:
            logger.info(f"Stopping process on port {port}, releasing device {target_inst.device_id}")
            target_inst.stop()
            self.instances.remove(target_inst)
            # 回收 Device ID 到资源池
            self.available_devices.append(target_inst.device_id)
            # 排序以便下次优先使用小号卡
            self.available_devices.sort() 
            # (可选) 从 used_devices 移除
            if target_inst.device_id in self.used_devices:
                self.used_devices.remove(target_inst.device_id)
