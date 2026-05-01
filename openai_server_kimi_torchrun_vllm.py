import os
import uuid
import time
import queue
import threading
import asyncio
import torch.distributed as dist
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import init_logger

# 1. Initialize Logger
logger = init_logger(__name__)

MODEL_NAME="kimi-k26"
MAX_TOKENS=222000

# Try to import vLLM's OpenAI protocol for maximum compatibility
try:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest, ChatCompletionResponse, ChatCompletionResponseChoice,
        ChatMessage, UsageInfo)
    # Also attempt to import model protocol
    try:
        from vllm.entrypoints.openai.engine.protocol import ModelCard, ModelList
        HAS_MODEL_PROTOCOL = True
    except ImportError:
        HAS_MODEL_PROTOCOL = False

    HAS_VLLM_PROTOCOL = True
    print("[INFO] Using vLLM OpenAI Protocol classes.")
except ImportError:
    HAS_VLLM_PROTOCOL = False
    HAS_MODEL_PROTOCOL = False
    print("[WARNING] vLLM OpenAI Protocol not found, using fallback models.")
    class ChatMessage(BaseModel):
        role: str
        content: str
        reasoning: Optional[str] = None

    class ChatCompletionRequest(BaseModel):
        model: Optional[str] = MODEL_NAME
        messages: List[Dict[str, str]]
        temperature: Optional[float] = 1.0
        top_p: Optional[float] = 0.95
        max_tokens: Optional[int] = MAX_TOKENS

# 2. Initialize the LLM (Weights are loaded ONLY ONCE here)
# Using the parameters from your original script
llm = LLM(
    model="/llm/models/Kimi-K2.6",
    tensor_parallel_size=16,
    pipeline_parallel_size=2,
    distributed_executor_backend="external_launcher",
    max_model_len=MAX_TOKENS,  
    gpu_memory_utilization=0.98,
    dtype="float16",
    kv_cache_dtype="auto",
    seed=1,
    reasoning_parser="kimi_k2",
    trust_remote_code=True,
    max_num_seqs=1
)

tokenizer = llm.get_tokenizer()

# 3. Get the Gloo CPU Process Group for broadcasting text
cpu_group = get_world_group().cpu_group
torch_rank = dist.get_rank(group=cpu_group)

# 4. Global Request Queue and Result Storage (Rank 0 only)
request_queue = queue.Queue()
results_data: Dict[str, Any] = {}
results_lock = threading.Lock()

if torch_rank == 0:
    app = FastAPI(title="vLLM Multi-Node OpenAI API")

    @app.get("/v1/models")
    @app.get("/models")
    async def show_available_models():
        model_name = MODEL_NAME
        if HAS_MODEL_PROTOCOL:
            return ModelList(data=[ModelCard(id=model_name, root=model_name)])
        return {
            "object": "list",
            "data": [{
                "id": model_name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "vllm"
            }]
        }

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
        request_id = str(uuid.uuid4())
        arrival_time = time.time()
        
        # Determine max tokens (handling deprecation)
        max_tokens = MAX_TOKENS
        if hasattr(request, "max_completion_tokens") and request.max_completion_tokens is not None:
            max_tokens = request.max_completion_tokens
        elif hasattr(request, "max_tokens") and request.max_tokens is not None:
            max_tokens = request.max_tokens

        # Extract prompt and params
        # In this sequential mode, we pass the data to the main loop
        request_dict = {
            "id": request_id,
            "messages": [m if isinstance(m, dict) else m.model_dump() for m in request.messages] if HAS_VLLM_PROTOCOL else request.messages,
            "temperature": request.temperature if request.temperature is not None else 1.0,
            "top_p": request.top_p if request.top_p is not None else 0.95,
            "max_tokens": max_tokens,
            "arrival_time": arrival_time,
        }

        # Put in queue for the main inference loop
        request_queue.put(request_dict)
        
        # Wait for result
        start_time = time.time()
        while True:
            with results_lock:
                if request_id in results_data:
                    res = results_data.pop(request_id)
                    return res
            
            await asyncio.sleep(0.1)
            # Optional: timeout
            if time.time() - start_time > 300: # 5 minutes timeout
                raise HTTPException(status_code=504, detail="Inference timeout")

    def run_api_server():
        logger.info("Starting FastAPI server on Rank 0...")
        uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")

    # Start API server in a background thread
    threading.Thread(target=run_api_server, daemon=True).start()
    
    print("\n" + "="*50)
    print("OpenAI API Server started on http://0.0.0.0:8000")
    print("Model loaded successfully! Ready for API requests.")
    print("="*50 + "\n")

# 5. The Main Inference Loop (All Ranks)
while True:
    # prompt_container holds the request data shared via broadcast
    # Format: [ {"id": ..., "messages": ..., "temperature": ..., ...} ]
    prompt_container = [None]

    if torch_rank == 0:
        # Wait for a request from the FastAPI thread
        try:
            # We use a short timeout so we can check for exit or other signals
            request_item = request_queue.get(timeout=1.0)
            prompt_container[0] = request_item
        except queue.Empty:
            pass

    # Broadcast the request from Rank 0 to ALL other ranks
    dist.broadcast_object_list(prompt_container, src=0, group=cpu_group)

    # Now, all ranks extract the data
    request_data = prompt_container[0]

    if request_data is None:
        continue # No request yet, loop again

    request_id = request_data["id"]
    messages = request_data["messages"]
    arrival_time = request_data.get("arrival_time", time.time())
    
    # Create sampling params for this request
    sampling_params = SamplingParams(
        temperature=request_data["temperature"],
        top_p=request_data["top_p"],
        max_tokens=request_data["max_tokens"]
    )

    # Format the prompt using the model's native chat template
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        chat_template_content_format="string"
    )

    # 6. Synchronized Generation (All ranks execute this simultaneously)
    start_inference_time = time.time()
    outputs = llm.generate([formatted_prompt], sampling_params, use_tqdm=False)
    end_inference_time = time.time()
    
    # 7. Package the result (Rank 0 only)
    if torch_rank == 0:
        request_output = outputs[0]
        completion = request_output.outputs[0]
        generated_text = completion.text
        
        # GLM-specific splitting: Check if the model used a thinking block
        thought = None
        answer = generated_text
        if "</think>" in generated_text:
            thought, answer = generated_text.split("</think>", 1)
            thought = thought.strip()
            answer = answer.strip()

        # --- Performance Metrics Calculation ---
        prompt_tokens = len(request_output.prompt_token_ids)
        output_tokens = len(completion.token_ids)
        
        # Try to extract metrics from vLLM engine if available
        metrics = getattr(request_output, "metrics", None)
        
        ttft = 0.0
        decode_time = 0.0
        total_time = end_inference_time - arrival_time
        inference_duration = end_inference_time - start_inference_time
        
        if metrics is not None:
            # v1 RequestStateStats format
            if hasattr(metrics, "first_token_ts") and metrics.first_token_ts > 0:
                # first_token_ts is monotonic, we might need to adjust or just use relative
                # If arrival_time is wall-clock, we usually compare against arrival_time
                # but if we can't get wall-clock from metrics, we use duration
                ttft = metrics.first_token_ts - metrics.scheduled_ts if metrics.scheduled_ts > 0 else 0
                decode_time = metrics.last_token_ts - metrics.first_token_ts if metrics.first_token_ts > 0 else 0
            # v0 RequestMetrics format fallback
            elif hasattr(metrics, "first_token_time"):
                ttft = metrics.first_token_time - metrics.arrival_time
                decode_time = metrics.finished_time - metrics.first_token_time

        # Manual fallback if metrics are missing/None
        if ttft <= 0:
            # In sync mode without engine metrics, we approximate
            # Total inference duration is all we have
            ttft = inference_duration * 0.1 # Purely dummy for visual box if unknown
            decode_time = inference_duration - ttft
            
        prefill_speed = prompt_tokens / ttft if ttft > 0 else 0
        decode_speed = output_tokens / decode_time if decode_time > 0 else 0

        # Print Telemetry Box
        print("\n" + "="*50)
        if thought:
            print(f"--- Model Thought Process ---")
            print(thought)
            print("-" * 50)
            print(f"{MODEL_NAME}: {answer}")
        else:
            print(f"{MODEL_NAME}: {generated_text}")
            
        print("\n" + "="*40)
        print("?? PERFORMANCE METRICS")
        print("="*40)
        print(f"Tokens Input    : {prompt_tokens}")
        print(f"Tokens Output   : {output_tokens}")
        print("-" * 40)
        if metrics is not None:
            print(f"Time to 1st Tok : {ttft:.3f} s (Engine)")
        else:
            print(f"Total Latency   : {total_time:.3f} s")
            print(f"Inference Time  : {inference_duration:.3f} s")
        print(f"Total Time      : {total_time:.3f} s")
        print("-" * 40)
        print(f"Overall Speed   : {output_tokens / inference_duration:.1f} tok/s")
        print("="*40 + "\n")

        # Construct OpenAI Response
        if HAS_VLLM_PROTOCOL:
            # Full OpenAI response
            usage = UsageInfo(
                prompt_tokens=len(outputs[0].prompt_token_ids),
                completion_tokens=len(outputs[0].outputs[0].token_ids),
                total_tokens=len(outputs[0].prompt_token_ids) + len(outputs[0].outputs[0].token_ids)
            )
            
            message = ChatMessage(role="assistant", content=answer)
            if thought:
                message.reasoning = thought # Store thought in vLLM extension field

            response = ChatCompletionResponse(
                model=MODEL_NAME,
                choices=[
                    ChatCompletionResponseChoice(
                        index=0,
                        message=message,
                        finish_reason="stop"
                    )
                ],
                usage=usage
            )
            final_res = response.model_dump()
        else:
            # Fallback simple JSON
            final_res = {
                "id": f"chatcmpl-{request_id}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": MODEL_NAME,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": answer,
                        "reasoning": thought
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": len(outputs[0].prompt_token_ids),
                    "completion_tokens": len(outputs[0].outputs[0].token_ids),
                    "total_tokens": len(outputs[0].prompt_token_ids) + len(outputs[0].outputs[0].token_ids)
                }
            }
        
        # Store for the FastAPI thread to pick up
        with results_lock:
            results_data[request_id] = final_res
