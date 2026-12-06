# OSIA File List (Excluding Binaries)

## Root Files
- .gitignore
- README.md
- SETUP.md
- pyrightconfig.json
- pytest.ini
- requirements.txt
- user_profile.json

## .agents/rules
- verification-and-git.md

## backend
- api.py
- app_settings.py
- context_engine.py
- context_trimmer.py
- db_manager.py
- dispatch_manager.py
- doc_rag_engine.py
- document_engine.py
- domain_seed_embeddings_cache.json
- domain_seeds.json
- hardware_monitor.py
- kobold_manager.py
- llama_server_manager.py
- llm_transport.py

## benchmarks
### Graphs
- 01_BEIR_NDCG10_BM25_Qwen_Harrier.png
- 02_BEIR_NDCG1_Qwen_Harrier.png
- 03_BEIR_Recall10_Qwen_Harrier.png
- 04_BEIR_MRR10_Qwen_Harrier.png
- 05_LongMemEval_Overall_Session_Metrics.png
- 06_LongMemEval_Turn_Recall_References.png
- 07_LongMemEval_Bucket_Session_Recall.png
- 08_LongMemEval_Bucket_Turn_Recall.png
- 09_LongMemEval_Stage2_Overall_QA.png
- 10_LongMemEval_Stage2_Category_Breakdown.png

### Root
- bench_beir.py
- bench_longmemeval.py
- bench_longmemeval_stage2.py
- llama_embed_server.py

## config
- extensions.json

## database
### attachments/documents
- doc_656beed4_OSIA Windows Inference Diagnostic  Fix Brief.pdf.md
- doc_8e2672e5_Camera Scale MVP  Technical Plan.pdf.md
- doc_bb28e226_test this noisy file.pdf.md
- doc_f9dba6fa_2_windows_cross_platform_plan.md.md

### attachments
- img_1c5c4347.jpg
- img_789a3133.jpg
- img_9c32e14f.jpg
- img_c1c5eb2c.jpg
- img_de6420f7.jpg

### doc_vectors/9e75ce32-11aa-499b-84f1-c07de79e8615
- data_level0.bin
- header.bin
- length.bin
- link_lists.bin

### slot_cache
- t5_Ternary-Bonsai-2.5.bin
- t5_Ternary-Bonsai-2.5.rcache.json
- t5_gemma-4-12b-qat.bin
- t5_gemma-4-12b-qat.rcache.json

### vector_store/4000558b-6d8d-4f17-a7df-1b24b7ed3efa
- data_level0.bin
- header.bin
- length.bin
- link_lists.bin

### Root
- .skip_inproc_llama_cpp
- doc_index.db
- doc_vectors/chroma.sqlite3
- music_index.db
- music_index.db-shm
- music_index.db-wal
- osia_ledger.db
- osia_ledger.db-shm
- osia_ledger.db-wal
- secrets.vault
- settings.json

## documentation
- 10_benchmark_results.md
- 1_codebase_architecture_reference.md
- 2_windows_cross_platform_plan.md
- 3_settings_page_and_encrypted_vault_plan.md
- OSIA Windows Inference Diagnostic & Fix Brief.pdf
- osia_files_list.md
- reply-to-winport.md

## flutter_ui/lib
### models
- chat_message.dart

### providers
- chat_provider.dart

### screens
- chat_screen.dart
- settings_screen.dart

### screens/widgets
- chat_bubble.dart
- hardware_monitor_card.dart
- message_input.dart
- thread_sidebar.dart
- tool_chain.dart
- top_bar.dart

### services
- api_service.dart
- settings_service.dart

### theme
- osia_theme.dart

### Root
- main.dart

## personas
- bestie.json
- coder.json
- default.json
- file_ops.json

## tests
- 1_test_brief.md
- __init__.py
- conftest.py
- test this noisy file.pdf
- test_01_config_contract.py
- test_02_db_thread_lifecycle.py
- test_03_tag_parsing.py
- test_04_concurrency_locking.py
- test_05_memory_rag.py
- test_06_stream_processor.py
- test_07_prompt_builder.py
- test_08_file_ops_tools.py
- test_09_doc_rag_integration.py
- test_api_upload.py
- test_concurrent.py
- test_document_memory_and_pinning.py
- test_document_pipeline.py
- test_e2e_stream.py
- test_eval_math.py
- test_gemini_tool.py
- test_kv_cache_and_tool_guards.py
- test_llm_transport.py
- test_music_ops.py
- test_ollama_native.py
- test_ollama_nothink.py
- test_ollama_stream.py
- test_onnx_reranker.py
- test_phase1_phase2_windows.py
- test_rag_memory_hardening.py
- test_ram.py
- test_router.py
- test_secrets_vault.py
- test_ttft_and_cache_optimization.py
- test_web_pack.py
- walkthrough.md

## tools
- __init__.py
- api.py
- batch_transfer_ops.py
- delete_ops.py
- dir_ops.py
- doc_memory_ops.py
- file_ops.py
- fs_common.py
- math_ops.py
- memory_ops.py
- metadata_ops.py
- move_copy_ops.py
- music_ops.py
- read_ops.py
- safety_gate.py
- search_ops.py
- shell_ops.py
- tool_cancel.py
- tool_registry.py
- web_ops.py
- write_ops.py

## llm_models
- README.md
- Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf
- Unlimited-OCR-Q5_K_M.gguf
- bonsai_prefix_stable.jinja
- gemma-4-12B-QAT-Q4_K_XL.gguf
- gemma4_prefix_stable.jinja
- harrier-oss-v1-0.6b.Q8_0.gguf
- koboldcpp-nocuda.exe
- mmproj-F16.gguf
- mmproj-Unlimited-OCR-F16.gguf
- mtp-gemma-4-Q8_0.gguf

## Excluded Binary Folders
- flutter_ui/ (Flutter UI binaries and dependencies, excluding lib/)
- llama_rocm/ (ROCm runtime libraries and DLLs)
