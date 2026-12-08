# Graph Report - AiMerlion  (2026-09-30)

## Corpus Check
- 88 files · ~611,276 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 2536 nodes · 4774 edges · 170 communities (126 shown, 44 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 117 edges (avg confidence: 0.88)
- Token cost: 114,762 input · 0 output

## Community Hubs (Navigation)
- Run Comparison & Audits
- Shared Stdlib Imports
- CRM Resume Workflow
- Resume Exporter & Role ML
- Classification Dashboard
- ML Engine
- Pipeline Entry & Config
- CLI Script Imports
- Stage0 Synthetic Generator
- AIExtractor v3 (archive)
- Text Extraction Utils (data)
- Text Extraction Utils (core)
- Accuracy Validator API
- Lite Evaluation
- Dataset Importers & SG Builder
- Review Dashboard
- Database Manager
- Annotate IAA Frontend
- AIExtractor Ollama Calls
- Prompt Optimizer
- Extraction Fix Tests
- Extraction Evaluator
- PDF Parsing Pipeline
- UltimateResumeExtractor Files
- Diagnostic Template Fixer
- DB Diagnostic Tool
- Header Field Extraction
- Feedback & ML Engine Docs
- CRM Workflow Eval
- Annotation Storage & Export
- AIExtractor v2 (archive)
- Golden Test Set Builder
- UltimateResumeExtractor (archive)
- SG/MY Probe & Act1 Eval
- Diagnostic Resume Selection
- Unsloth Fine-tuning
- DB Extraction Persistence
- Deep Field Extraction
- BERT Extractor
- Document Parser
- Annotate Classification Frontend
- Queue Annotators & IAA Toggle
- AIExtractor v1 (archive)
- BERT NER Training
- Experience Regex Extraction
- Feedback Loop (core)
- Curriculum Training Plan
- Extraction Validation
- Ollama Training Converter
- Training Guide Pipeline
- Mega-regex Extraction (archive)
- Architecture & Act 0 Docs
- Education Regex Extraction
- AI Validator
- Annotation App & Routes
- Batch Processing (archive)
- Majinuub Import
- Lite Training Prep
- NER Entity Schema
- Training Exporter
- Pre-Annotator
- Text Preprocessor
- Annotate Editor Core JS
- File Processing (archive)
- Gemini Client & Banks
- SkillSpan Import
- BIO Tagger & Tokenizer
- Annotation Queue Routes
- Mega-regex & Email (core)
- NER Engine
- Inter-annotator Agreement
- spaCy NER Training
- Institution Normalizer Tests
- Stage0 LITE Docs
- Synthetic Lite Polish
- Hybrid Raw Text Extractor
- QC Inspection
- Comprehensive Extraction Tests
- Degree Normalizer Tests
- Annotate Page Template
- Annotate Save Preview JS
- Annotate UI Extras JS
- Labeling Tool
- Feedback Loop (data)
- Marker PDF Extractor
- AiMerlion Eval Scorer
- Classification Routes
- Fine-tuned Extractor (archive)
- Folder Migration (archive)
- Pattern Learning (core)
- JSONL to JSON
- ShareGPT Training Prep
- Pattern Learning (data)
- Skills Regex Extraction
- BERT Entry Grouping
- Resume Fine-tuner
- Annotation App Entry
- IAA Routes
- Annotate Page Markup
- Section to JSON (archive)
- Phone Extraction (core)
- Correction Reports (core)
- LoRA Fine-tune & Merge
- Degree Normalization
- Phone Extraction (archive)
- Section to JSON (core)
- Content Bank Stats
- Schema Conformance
- Hallucination Triage
- Majinuub Console
- SkillSpan Console
- NER & Classifier Trainers
- README Architecture
- Annotate Panels JS
- Queue Export JS
- Queue Stats JS
- DOB & Contact (archive)
- Interactive Correction (core)
- Correction Reports (data)
- Correction Learning (data)
- Interactive Correction (data)
- SG Institution Normalizer
- Unsloth Console
- Train NER Console
- Date & Org Edge Cases
- Queue Page Template
- Name Extraction (archive)
- Folder Name Extraction
- Performance Monitor (core)
- Performance Monitor (data)
- Index Migration
- Optimized Prompts
- Normalizer Test Fixtures
- Dataset Split
- NER Torch Dataset
- Schema Remap & Skill Cleanup
- Nested Entity Layers
- OCR Init (archive)
- Resume Check
- Experience Dedup
- Bulk Normalize Tests
- Missing DB Tests
- Phone Sanitization
- DB Schema Init
- List Resumes
- Language Extraction
- Classifier Reports
- Classification DB Teardown
- JSON Jinja Filter
- analysis Package
- annotation Package
- Annotate Init Sequence
- archive Package
- dashboards Package
- Data Config
- data Package
- data_prep Package
- diagnostics Package
- GGUF Export
- ml Package
- SkillSpan Model Test
- tests Package
- Flask route
- Flask teardown
- regex Match
- Logger
- Enum
- ndarray

## God Nodes (most connected - your core abstractions)
1. `AIExtractor` - 96 edges
2. `UltimateResumeExtractor` - 69 edges
3. `UltimateResumeExtractor` - 56 edges
4. `DatabaseManager` - 48 edges
5. `PromptOptimizer` - 29 edges
6. `EntitySchema` - 26 edges
7. `get_db()` - 24 edges
8. `SpanAnnotation` - 24 edges
9. `AIExtractor` - 21 edges
10. `FeedbackLoopSystem` - 20 edges

## Surprising Connections (you probably didn't know these)
- `Alpaca Instruction Format` --semantically_similar_to--> `ShareGPT Conversation JSONL Format`  [INFERRED] [semantically similar]
  data/data_gen/training/data_card.md → TRAINING_GUIDE.md
- `_parse_ai_response multi-strategy JSON parsing` --semantically_similar_to--> `_fix_malformed_lists repair shop`  [INFERRED] [semantically similar]
  project_documentation.txt → CODE_DOCUMENTATION.md
- `AI-First with Regex Fallback` --semantically_similar_to--> `Hybrid Regex+AI Extraction Strategy`  [INFERRED] [semantically similar]
  project_documentation.txt → CODE_DOCUMENTATION.md
- `NER Training Data Export (CoNLL/spaCy/HuggingFace)` --semantically_similar_to--> `prepare_training_data (annotations to JSONL)`  [INFERRED] [semantically similar]
  annotation/templates/index.html → TRAINING_GUIDE.md
- `process_resumes()` --uses--> `FeedbackLoopSystem`  [INFERRED]
  archive/mainONE.py → core/utils.py

## Import Cycles
- 3-file cycle: `annotation/app.py -> annotation/routes/classify.py -> annotation/queries.py -> annotation/app.py`
- 3-file cycle: `annotation/app.py -> annotation/routes/iaa.py -> annotation/queries.py -> annotation/app.py`
- 3-file cycle: `annotation/app.py -> annotation/routes/annotate.py -> annotation/queries.py -> annotation/app.py`

## Hyperedges (group relationships)
- **Curriculum stage progression with replay mixing** — docs_todo_stage1_schema, docs_todo_stage2_international, docs_todo_stage3_sgmy, docs_todo_stage4_hardcases, docs_todo_stage5_dpo, docs_todo_replay_mixed_lora [EXTRACTED 1.00]
- **Annotation to Fine-tuned Ollama Model Pipeline** — readme_ner_annotation_tool, training_guide_resume_extractions_db, training_guide_prepare_training_data, training_guide_unsloth_llm_finetuning, training_guide_gguf_export, training_guide_ollama_deployment [EXTRACTED 1.00]
- **Inter-Annotator Agreement Workflow** — annotation_templates_index_iaa_mode_toggle, annotation_templates_index_annotator_manager, annotation_templates_annotate__body_iaa_mode_banner, annotation_templates_annotate__body_iaa_dashboard_modal, annotation_templates_annotate_iaa [INFERRED 0.85]
- **Stage 0 LITE Train-and-Evaluate Loop** — data_data_gen_training_data_card_stage_0_lite_synthetic_dataset, data_data_gen_training_data_card_recommended_lora_settings, readme_evaluate_lite, readme_golden_test_set, data_data_gen_training_data_card_f1_decision_threshold [EXTRACTED 1.00]

## Communities (170 total, 44 thin omitted)

### Community 0 - "Run Comparison & Audits"
Cohesion: 0.06
Nodes (72): add_cors_headers(), api_candidate_detail(), api_compare(), api_list_files(), _classify_change(), compare_runs(), _compute_candidate_diffs(), _compute_field_trends() (+64 more)

### Community 1 - "Shared Stdlib Imports"
Cohesion: 0.10
Nodes (29): Evaluation Framework for Resume Extraction Measures accuracy against ground…, AI Extractor using your fine-tuned model Works directly with HuggingFace format…, 🌸 AI EXTRACTOR - The Multilingual Extraction DIVA! 🌸 Powered by AI for resume…, 🌸 AI EXTRACTOR - The Multilingual Extraction DIVA! 🌸 Powered by AI for resume…, 🌸 AI EXTRACTOR - English Resume Specialist 🌸 Refactored to enforce strict JSON…, collections, coloredlogs, contextlib (+21 more)

### Community 2 - "CRM Resume Workflow"
Cohesion: 0.10
Nodes (54): as_list(), blank_profile(), build_autofill_js(), build_review(), coerce_profile(), dedupe_dicts(), despace_text(), extract_review() (+46 more)

### Community 3 - "Resume Exporter & Role ML"
Cohesion: 0.07
Nodes (29): classify_function(), classify_industry(), export_csv(), export_individual_json(), export_json(), export_ml_training(), fetch_candidates(), main() (+21 more)

### Community 4 - "Classification Dashboard"
Cohesion: 0.06
Nodes (40): api_classify_all(), api_classify_one(), api_save_classification(), api_stats(), auto_classify_candidate(), candidate_detail(), compute_accuracy(), ensure_classification_table() (+32 more)

### Community 5 - "ML Engine"
Cohesion: 0.08
Nodes (18): joblib, AnomalyDetector, AutoCorrectionSuggester, extract_features(), extract_features_batch(), ExtractionConfidenceScorer, main(), MLEngine (+10 more)

### Community 6 - "Pipeline Entry & Config"
Cohesion: 0.08
Nodes (32): compare_extraction(), Compares the raw text of a resume with the extracted data for a given candidate., Asks the user to save the extracted data and update the progress checkpoint., save_data_and_progress(), main.py This module serves as the primary entry point and orchestrator for the…, 💾 Save extraction results for future improvement!, save_extraction_feedback(), config.py This module centralizes all configuration settings for the AiMerlion… (+24 more)

### Community 7 - "CLI Script Imports"
Cohesion: 0.08
Nodes (21): main(), tally_case(), main(), rollback(), argparse, build_content_banks.py 💎✨ FAIRY CODEMOTHER'S CONTENT BANK BUILDER ✨💎 Uses…, fix_failed_banks.py 💎 Quick rebuild for sg_schools and certifications with…, gemini_client.py 💎✨ FAIRY CODEMOTHER'S SIMPLE GEMINI WRAPPER ✨💎 Lightweight… (+13 more)

### Community 8 - "Stage0 Synthetic Generator"
Cohesion: 0.08
Nodes (42): build_generation_prompt(), call_ollama(), generate_email(), generate_phone(), is_leaked(), load_content_banks(), load_golden_blacklist(), load_progress() (+34 more)

### Community 9 - "AIExtractor v3 (archive)"
Cohesion: 0.08
Nodes (20): AIExtractor, Any, Logger, 🛠️ PURE MANUAL EXTRACTION - No AI involved! This is the BACKBONE, honey! 💪, 🎯 Extract skills using PURE REGEX, 💅 The English Resume Extraction Specialist! Separates Hard/Soft skills and…, 💼 Extract work experience using IMPROVED REGEX Now handles markdown, flexible…, Test if the Ollama model is ready to serve! (+12 more)

### Community 10 - "Text Extraction Utils (data)"
Cohesion: 0.06
Nodes (38): clear_checkpoint(), detect_folder_structure(), display_menu(), extract_text(), extract_text_from_docx(), extract_text_from_image(), extract_text_from_pdf(), extract_text_from_txt() (+30 more)

### Community 11 - "Text Extraction Utils (core)"
Cohesion: 0.06
Nodes (37): clear_checkpoint(), detect_folder_structure(), display_menu(), extract_text(), extract_text_from_docx(), extract_text_from_image(), extract_text_from_pdf(), extract_text_from_txt() (+29 more)

### Community 12 - "Accuracy Validator API"
Cohesion: 0.12
Nodes (34): add_cors_headers(), _ai_score_candidates(), api_candidate_file_info(), api_get_all_reviews(), api_get_candidate(), api_get_candidate_reviews(), api_get_extraction_log(), api_get_metrics() (+26 more)

### Community 13 - "Lite Evaluation"
Cohesion: 0.11
Nodes (33): aggregate_scores(), bar(), education_f1(), key(), exact_match(), init_baseline(), init_finetuned(), _iter_top_level_objects() (+25 more)

### Community 14 - "Dataset Importers & SG Builder"
Cohesion: 0.10
Nodes (25): classify_resumes(), Classifies resumes as Japanese, English, or both, and exports the results to a…, csv, Cursor, cleanup_source(), Console, ensure_tables_exist(), get_next_candidate_id() (+17 more)

### Community 15 - "Review Dashboard"
Cohesion: 0.14
Nodes (32): api_mark_reviewed(), api_ml_score(), api_ml_suggestions(), api_ml_train(), api_save_all(), api_save_field(), api_search_raw_text(), api_unmark_reviewed() (+24 more)

### Community 16 - "Database Manager"
Cohesion: 0.07
Nodes (18): DatabaseManager, 📊 Get a comprehensive summary of the database! Returns: Dict with counts,…, 📊✨ Print a GORGEOUS stats report to console! This is the "after-party recap" —…, 🔄 Get list of candidate IDs that need re-processing! Useful after you've…, 👋 Gracefully close the database connection. Always call this when you're done,…, 🔀 Compare ALL extraction attempts for a candidate! If a candidate was processed…, 🔍 Search through raw resume texts for a keyword! Great for finding patterns…, 📤 Export all structured extractions to JSON! Useful for backup or for sharing… (+10 more)

### Community 17 - "Annotate IAA Frontend"
Cohesion: 0.14
Nodes (26): autoDetectIAAMode(), buildEntityHeatmapSection(), changeAnnotatorName(), changeIAAAnnotatorName(), confirmAddAnnotator(), confirmAnnotatorName(), enterIAAMode(), f1Background() (+18 more)

### Community 18 - "AIExtractor Ollama Calls"
Cohesion: 0.09
Nodes (16): AIExtractor, 🎭 FAIRY CODEMOTHER'S ACRONYM DICTIONARY v6.0! 💅 Known skill acronyms that…, 🎭 FAIRY CODEMOTHER'S MULTI-WORD SKILL VALIDATOR! 💅 Some skills are naturally…, 🧹 Clean whitespace, tabs, and formatting artifacts from education text, Helper to call Ollama and return raw text response. Args: schema: Optional JSON…, 📝 Find the contact/header area of the resume (usually first 2000 chars). This…, 🎭 AI-DRIVEN SECTION DETECTION! Uses the LLM to intelligently segment the resume…, Logger (+8 more)

### Community 20 - "Extraction Fix Tests"
Cohesion: 0.08
Nodes (29): clean_text_for_extraction(), extract_achievements(), extract_all_fields(), extract_certifications(), extract_date_of_birth(), extract_education_date_first_format(), extract_email(), extract_experience_date_first_format() (+21 more)

### Community 21 - "Extraction Evaluator"
Cohesion: 0.09
Nodes (16): ExtractionEvaluator, main(), Compare extracted data against ground truth. Returns: Dictionary with…, Evaluates extraction accuracy against ground truth labels. Provides detailed…, Determine quality of match between extracted and ground truth values. Returns:…, Initialize evaluator with path to labeled dataset. Args: dataset_path: Path to…, Normalize value for comparison., Parse date to YYYY-MM-DD format for comparison. (+8 more)

### Community 22 - "PDF Parsing Pipeline"
Cohesion: 0.11
Nodes (21): extract_raw_text(), diagnose_missing_text(), Comprehensive diagnosis of missing text, difflib, docx, document_parser.py This module provides robust document parsing capabilities…, get_marker_extractor(), Get or create the global Marker extractor instance This ensures models are only… (+13 more)

### Community 23 - "UltimateResumeExtractor Files"
Cohesion: 0.11
Nodes (3): Run the EXACT same per-file extraction branching as…, 🔍 Find the contact information section Expanded search radius for SG-style…, UltimateResumeExtractor

### Community 24 - "Diagnostic Template Fixer"
Cohesion: 0.11
Nodes (23): copy, find_and_clear_pycache(), main(), 🧹 FAIRY CODEMOTHER'S CACHE BUSTER & VERIFIER Run this BEFORE running your…, Find and delete all __pycache__ directories, Check if ai_extractor.py has the fix, verify_ai_extractor(), build_blank_extraction() (+15 more)

### Community 25 - "DB Diagnostic Tool"
Cohesion: 0.14
Nodes (24): analyze_failure_patterns(), colorize_match(), correct_candidate(), find_all_problems(), generate_improvement_report(), investigate_candidate(), list_candidates_for_review(), main() (+16 more)

### Community 26 - "Header Field Extraction"
Cohesion: 0.10
Nodes (12): 🎯 PASS 1: Extract HEADER fields (Personal Info) - ENHANCED VERSION! 🌟 FAIRY…, 📝§ Extract email using PURE REGEX - bulletproof extraction! Returns the first…, âœ… Validate that a string is actually an email address format. Returns False…, Extract phone number using pure regex for Singapore (+65) and Malaysia (+60).…, Validate a candidate phone string is a plausible SG or MY number. Accepts…, 📋 Parse recruiter 'summary sheet' tables (| Label | Value |) where personal…, 🏢 True when a phone match sits in a recruiter/agency footer (fax line, company…, 🏢 True when `phone` (however formatted — possibly returned by the AI) only ever… (+4 more)

### Community 27 - "Feedback & ML Engine Docs"
Cohesion: 0.10
Nodes (20): AIValidator, Checkpointing (save/load_checkpoint), FAST_MODEL / SMART_MODEL settings, Feature Flags (USE_AI_EXTRACTION, USE_MARKER_PDF), FeedbackLoopSystem, InteractiveCorrectionSystem, marker-pdf library, Marker Singleton Loader (get_marker_extractor) (+12 more)

### Community 28 - "CRM Workflow Eval"
Cohesion: 0.22
Nodes (22): best_match(), evaluate(), _flat_strings(), jaccard(), loc_match(), loose_eq(), main(), name_match() (+14 more)

### Community 29 - "Annotation Storage & Export"
Cohesion: 0.11
Nodes (3): AnnotationStorage, DataExporter, Connection

### Community 30 - "AIExtractor v2 (archive)"
Cohesion: 0.12
Nodes (12): AIExtractor, Logger, 🔧 Parse JSON from Suzume's response with multiple fallback strategies, 💅 The MULTILINGUAL AI Queen! Specializes in Japanese resumes!, 🎨 Clean and standardize extracted results using our new utility functions!, Clean and validate name, Standardize phone number format, Standardize date to YYYY-MM-DD format (+4 more)

### Community 31 - "Golden Test Set Builder"
Cohesion: 0.13
Nodes (20): build_golden_record(), completeness_score(), detect_ethnicity_tag(), filter_real_annotations(), link_with_raw_text(), main(), print_header(), Path (+12 more)

### Community 32 - "UltimateResumeExtractor (archive)"
Cohesion: 0.11
Nodes (8): Match, 🔍 ULTRA STRICT validation - is this REALLY a name?, Check if a single word looks like part of a name, Calculate similarity ratio between two texts (0.0 to 1.0), 💡 Extract name from folder name like "108_Mr ATWAL Prateek", 🧠 Apply patterns we've learned from corrections!, 🎭 THE ULTIMATE DIVA! This queen relies on POWERFUL regex patterns and strategic…, UltimateResumeExtractor

### Community 33 - "SG/MY Probe & Act1 Eval"
Cohesion: 0.16
Nodes (17): call_model(), extract_json(), is_empty(), main(), norm(), eval_act1_format.py — Act 1 format-compliance REPORT CARD. Runs your fine-tuned…, score_one(), call_model() (+9 more)

### Community 34 - "Diagnostic Resume Selection"
Cohesion: 0.15
Nodes (20): detect_ethnicity_tag(), fetch_candidate_pool(), load_pool_assignments(), looks_like_sg_my_resume(), main(), print_header(), Path, select_diagnostic_resumes.py 🩺✨ FAIRY CODEMOTHER'S DIAGNOSTIC RESUME SELECTOR… (+12 more)

### Community 35 - "Unsloth Fine-tuning"
Cohesion: 0.13
Nodes (18): create_modelfile(), evaluate_model(), export_to_gguf(), load_training_data(), main(), _normalize_value(), finetune_unsloth.py 💅✨ FAIRY CODEMOTHER'S UNSLOTH FINE-TUNING PIPELINE ✨💅…, 📋 Load training data from JSONL files. Supports TWO formats: 1.… (+10 more)

### Community 36 - "DB Extraction Persistence"
Cohesion: 0.12
Nodes (10): 🎭 Context manager for safe database operations. Usage: with db.get_connection()…, ✅ Mark a candidate's extraction as manually reviewed. After a human verifies…, ✏️ Manually correct a specific field for a candidate. When you find a wrong…, 🗑️ Delete ALL data for a candidate (raw, structured, and logs). Use with…, 🔧 Safely convert a value to JSON string for dual storage. Handles pipe-…, 📸 Save the RAW extracted text from a resume. This is the "before" photo — we…, 💃 Save the STRUCTURED extraction results! This takes the same result dict that…, 🧹 Remove duplicate rows from structured_extractions. Older runs of main.py… (+2 more)

### Community 37 - "Deep Field Extraction"
Cohesion: 0.11
Nodes (9): Any, 📝ž Extract references VERBATIM if present., 🎮 Extract hobbies/interests VERBATIM., Use BERT NER (NEREngine) to fill in fields that regex extraction missed. Only…, 📝 Extract professional summary/objective section VERBATIM. Does NOT paraphrase…, 🏅 Extract certifications/licenses VERBATIM. Captures: name, issuer, date,…, 🗣 FAIRY CODEMOTHER'S HEADER LANGUAGE EXTRACTOR! 💅 Singapore resumes often have…, 🚀 Extract projects with descriptions VERBATIM. (+1 more)

### Community 38 - "BERT Extractor"
Cohesion: 0.14
Nodes (11): BERTExtractor, NERResult, Path, Run the model over `text` (with sliding window for long texts). Returns…, Collapse BIO token sequence into (entity_text, entity_type, position) triples.…, Join wordpiece tokens: ['word', '##piece'] → 'wordpiece'., Run NER on `text` and return a dict of entity type → list of strings. Example::…, Run section-aware NER on a `PreparedResume` (from… (+3 more)

### Community 39 - "Document Parser"
Cohesion: 0.13
Nodes (12): DocumentParser, parse_document(), Normalize file path for Windows compatibility. Converts forward slashes to…, Parse PDF with intelligent OCR fallback. Strategy: 1. Try pdfplumber first…, Extract text from PDF using pdfplumber. Args: file_path: Path to the PDF file…, Extract text from PDF using OCR (Tesseract + pdf2image). Uses the same simple,…, Check if extracted text is meaningful (not gibberish or empty). Criteria for…, Parse DOCX file and extract text. Args: file_path: Path to the DOCX file… (+4 more)

### Community 40 - "Annotate Classification Frontend"
Cohesion: 0.16
Nodes (16): addSkillTag(), buildTagPalette(), CORE_TAGS, currentHardSkills, currentSoftSkills, currentTags, FUNCTION_OPTIONS, GROUP_COLORS (+8 more)

### Community 41 - "Queue Annotators & IAA Toggle"
Cohesion: 0.22
Nodes (18): addAnnotatorFromModal(), cancelDeleteAnnotator(), closeAnnotatorManager(), closeAnnotatorManagerOnBackdrop(), closeAnnotatorManagerOnEscape(), closeTracker(), closeTrackerOnBackdrop(), closeTrackerOnEscape() (+10 more)

### Community 42 - "AIExtractor v1 (archive)"
Cohesion: 0.13
Nodes (10): AIExtractor, 🔧 Parse JSON from Suzume's response with multiple fallback strategies, 💅 The MULTILINGUAL AI Queen! Specializes in Japanese resumes!, 🎨 Clean and standardize extracted results using our new utility functions!, Clean and validate name, Standardize phone number format, Standardize date to YYYY-MM-DD format, 🔍 Validate regex results and fill in missing fields with AI (+2 more)

### Community 43 - "BERT NER Training"
Cohesion: 0.15
Nodes (17): BertTokenizerFast, _find_span(), load_jsonl(), main(), make_compute_metrics(), ml/bert_ner_train.py ==================== Fine-tunes a BERT token classifier…, Sort spans by position and remove overlaps (earlier / longer span wins)., Convert one training record to (cleaned_text, [(start, end, label), ...]).… (+9 more)

### Community 44 - "Experience Regex Extraction"
Cohesion: 0.12
Nodes (9): 🎭 FAIRY CODEMOTHER'S SPECIAL! 💅 Handles Singapore/UK resume format where dates…, 💼 Extract work experience using IMPROVED REGEX v7.0 🎭 FAIRY CODEMOTHER'S LATEST…, 🎯 Smart split for headers WITHOUT comma separator. Handles SG/MY patterns like:…, Strip a leading list marker from a description line, including the OCR…, True when a candidate company/role string is NOT a usable job header: empty, a…, Parse a header string into (role, company). Handles the explicit "Role,…, True when `s` looks like the tail of a job title that OCR wrapped onto the next…, 🧹 Remove markdown formatting that confuses regex! 🎭 FAIRY CODEMOTHER'S ENHANCED… (+1 more)

### Community 45 - "Feedback Loop (core)"
Cohesion: 0.16
Nodes (9): FeedbackLoopSystem, 💅 The ULTIMATE Learning System without Fine-tuning! This fabulous system learns…, 💾 Save EVERY extraction result for learning!, 🧠 Learn patterns from corrections!, 🔍 Extract hints from context around the value, 💡 Suggest improved patterns based on learning!, Load learned patterns, Save learned patterns (+1 more)

### Community 46 - "Curriculum Training Plan"
Cohesion: 0.16
Nodes (18): Curriculum Training Plan (todo.md), Blackwell eval-path cross-entropy patch, validation/check_leakage.py, Checkpoint naming {model}_{stage}_{date}_{git_sha}, Curriculum Training Plan (Stages 0-5), Synthetic Diversity Matrix, Golden SG/MY Test Set, Leakage Prevention (golden vs exemplar pool) (+10 more)

### Community 47 - "Extraction Validation"
Cohesion: 0.11
Nodes (9): 🧚‍♀️✨ FAIRY CODEMOTHER'S ULTIMATE TEXT NORMALIZER v1.0! ✨🧚‍♀️ This method MUST…, 🔍 Merge Regex + AI results - COMPREHENSIVE VERSION Extracts ALL resume sections…, 🎨 Final Cleanup - COMPREHENSIVE VERSION Ensures all extracted fields are…, 🎭 THE ULTIMATE QUALITY CONTROL METHOD! 🎭 This is like having a STRICT fashion…, 🧹 Validate and clean skills list — REJECT sentence fragments! Fairy…, 💼 Validate work experience entries! This is like checking if everyone at a job…, 🎓 Validate education entries! This is like checking if someone's degree is REAL…, 🏅 Validate certifications! This is like checking if someone's awards are REAL… (+1 more)

### Community 48 - "Ollama Training Converter"
Cohesion: 0.12
Nodes (7): AnnotationDataExtractor, generate_training_report(), main(), ModelfileGenerator, Connection, 🚀 Main entry point for the training pipeline. Usage: python -m…, TrainingDataConverter

### Community 49 - "Training Guide Pipeline"
Cohesion: 0.16
Nodes (17): BIO Tag Preview Modal, NER Training Data Export (CoNLL/spaCy/HuggingFace), Recommended LoRA/Training Settings (r=16, alpha=32), NER Annotation Tool (Flask, port 5055), NER Schema (entity schema, tokenizer, BIO tagger, IAA), Training Data & ML Guide, Graduate Employment Survey (reference data), LoRA Adapters (+9 more)

### Community 50 - "Mega-regex Extraction (archive)"
Cohesion: 0.12
Nodes (8): 👤 Extract names from ENGLISH resumes! Much simpler without Japanese complexity!, ✅ Validate if text is really an English name, 🧹 Clean resume text BEFORE extraction! This fixes encoding issues that break…, 🌟 MEGA REGEX for ENGLISH resumes only! Cleaner, faster, more accurate! 🧚‍♀️ NOW…, 📱 BULLETPROOF phone extraction with INTERNATIONAL support! NOW SUPPORTS: -…, 📱 Format phone number based on detected country, 🎂 Extract date of birth from ENGLISH resumes! Returns YYYY-MM-DD format., 🔍 Find the contact information section

### Community 51 - "Architecture & Act 0 Docs"
Cohesion: 0.15
Nodes (15): AIExtractor, Phone/Date Standardization, _fix_malformed_lists repair shop, Ollama Backend, _validate_deep_extraction quality check, Act 0 Diagnostic Gate Summary, Diagnostic case template (model_output, ground_truth, field_evaluation), Failure root-cause taxonomy (llm_weakness, post_processing, schema_issue, prompt_issue, ocr_issue) (+7 more)

### Community 52 - "Education Regex Extraction"
Cohesion: 0.12
Nodes (9): 🎓 FAIRY CODEMOTHER'S EDUCATION EXTRACTOR for Date-First Format! 💅 Enhanced for…, Extract education from label-value formats common in Singapore resumes.…, Extract education from "Highest Qualification:" inline in personal details.…, 🎓 Parse one-line education entries inside the EDUCATION section of the form:…, Extract education using multi-format waterfall v8.0 Extraction order: 1. Date-…, 🎭 FAIRY CODEMOTHER'S ENHANCED SECTION DETECTOR v3.0! 💅 This is like a GPS for…, Delegates to extraction.text_preprocessor.detect_sections()., 🎯 Extract content from a specific section safely! This is like getting the… (+1 more)

### Community 53 - "AI Validator"
Cohesion: 0.12
Nodes (9): AIValidator, 💅 The AI Assistant that helps validate and extract tricky data!, 🎯 Use AI to extract specific fields from REALLY messy text! ENHANCED version…, 📧 Validate email format!, 📱 Validate and format phone numbers! Returns: (is_valid, formatted_number), 🎂 Validate and format date of birth! Returns: (is_valid, formatted_date), 🔧 Use AI to fix text that might be vertically formatted, 🔍 Validate if the extracted text is REALLY a person's name! Returns: (is_valid,… (+1 more)

### Community 54 - "Annotation App & Routes"
Cohesion: 0.24
Nodes (14): get_db(), api_annotator_tracker(), api_annotators_add(), api_annotators_delete(), api_annotators_list(), route, Registered annotators: list/add/delete and the progress tracker., api_download() (+6 more)

### Community 55 - "Batch Processing (archive)"
Cohesion: 0.14
Nodes (15): find_candidate_folders(), find_resume_files(), generate_reports(), get_user_settings(), list_candidates_and_files(), main(), process_resumes(), 🔍 Check for folders without resume files (+7 more)

### Community 56 - "Majinuub Import"
Cohesion: 0.23
Nodes (13): analyze_dataset(), convert_dataset(), download_dataset(), format_as_sharegpt(), _format_duration(), load_dataset(), main(), map_majinuub_to_aimerlion() (+5 more)

### Community 57 - "Lite Training Prep"
Cohesion: 0.22
Nodes (15): _as_list(), build_data_card(), build_output_json(), convert_to_alpaca(), load_jsonl(), main(), Path, Random (+7 more)

### Community 58 - "NER Entity Schema"
Cohesion: 0.21
Nodes (4): Enum, EntityCategory, EntitySchema, EntityType

### Community 61 - "Text Preprocessor"
Cohesion: 0.17
Nodes (14): clean(), detect_sections(), _find_section_header_start(), PreparedResume, preprocess(), extraction/text_preprocessor.py ================================ Standalone…, Replace every character in `chars` with `replacement`., Stage 1: normalise raw resume text. Order matters — encoding fixes first, then… (+6 more)

### Community 62 - "Annotate Editor Core JS"
Cohesion: 0.19
Nodes (12): annotations, buildPalette(), CANDIDATE_ID, clearAll(), COLOR_MAP, deleteAnnotation(), escapeHtml(), RAW_TEXT (+4 more)

### Community 63 - "File Processing (archive)"
Cohesion: 0.14
Nodes (6): 📄 Enhanced text extraction with PDF inspection - uses OCR only when images…, Extract selectable/highlightable text from PDF using Marker, pdfplumber, or…, 🔀 Concatenate text extraction + OCR results Keeps ALL text from both sources to…, ✨ Processes all resume files - ENGLISH ONLY!, 📸 Extract text from PDF using OCR Uses the same simple approach as test_ocr.py…, 🎯 Process a single resume file as an individual candidate

### Community 64 - "Gemini Client & Banks"
Cohesion: 0.16
Nodes (12): build_bank(), extract_json_from_response(), main(), Path, Extract JSON object from LLM response, handling markdown fencing., Build a single content bank file., main(), GeminiClient (+4 more)

### Community 65 - "SkillSpan Import"
Cohesion: 0.29
Nodes (12): analyze_documents(), cleanup_previous_import(), download_all_splits(), download_split(), generate_sharegpt_jsonl(), group_sentences_into_documents(), import_to_sqlite(), load_split() (+4 more)

### Community 66 - "BIO Tagger & Tokenizer"
Cohesion: 0.21
Nodes (4): BIOTagger, main(), ResumeTokenizer, Token

### Community 67 - "Annotation Queue Routes"
Cohesion: 0.24
Nodes (12): get_candidates_for_annotation(), get_structured_data(), Read-only DB helpers: annotation queue, raw text, structured extraction rows., api_bio_preview(), api_export(), api_pre_annotate(), api_stats(), index() (+4 more)

### Community 68 - "Mega-regex & Email (core)"
Cohesion: 0.16
Nodes (5): 📊 Extract data from table/structured resume formats. Optimized for Singapore…, 📨 Collect email candidates from `source`, most-authoritative first: 1) mailto:…, 🫥 Remove invisible/zero-width characters that PDF extraction or anti-scrape…, 🧽 Produce an email-search-only copy of `text` that repairs addresses broken by…, 🧼 Return a single clean email address from messy input. Handles: - Markdown…

### Community 69 - "NER Engine"
Cohesion: 0.18
Nodes (9): get_ner_engine(), NEREngine, Any, Logger, Extract specific types of entities (e.g. ['Companies worked at',…, Lazy load the transformer pipeline, 🧹 Clean structural noise for BERT while preserving semantic context. Replaces…, Extract entities line-by-line and apply post-processing fixes. Line-by-line… (+1 more)

### Community 70 - "Inter-annotator Agreement"
Cohesion: 0.23
Nodes (3): InterAnnotatorAgreement, to_span_anns(), Any

### Community 71 - "spaCy NER Training"
Cohesion: 0.30
Nodes (11): evaluate_ner_model(), load_annotated_documents(), main(), Any, save_pipeline_report(), split_data(), train_classifier(), train_ner_model() (+3 more)

### Community 73 - "Stage0 LITE Docs"
Cohesion: 0.17
Nodes (13): Hybrid Regex+AI Extraction Strategy, Stage 0 LITE Training Dataset Card, Alpaca Instruction Format, F1 Lift Decision Threshold, Stage 0 LITE Synthetic SG/MY Resumes, Stratified-by-Ethnicity Train/Val Split, Stage 0 LITE Data Card (old), Stage 0 LITE Evaluation Report (+5 more)

### Community 74 - "Synthetic Lite Polish"
Cohesion: 0.24
Nodes (12): expand_companies_bank(), fill_location(), load_jsonl(), main(), normalize_industries(), Path, Random, polish_synthetic_lite.py 💎✨ FAIRY CODEMOTHER'S POST-GENERATION POLISH SCRIPT ✨💎… (+4 more)

### Community 76 - "QC Inspection"
Cohesion: 0.23
Nodes (12): box(), format_sample(), line(), load_jsonl(), main(), Path, quick_sanity_check(), qc_inspect.py 💎✨ FAIRY CODEMOTHER'S SYNTHETIC RESUME QC VIEWER ✨💎 Lets you… (+4 more)

### Community 77 - "Comprehensive Extraction Tests"
Cohesion: 0.26
Nodes (3): ComprehensiveExtractionTester, main(), Any

### Community 79 - "Annotate Page Template"
Cohesion: 0.17
Nodes (5): _shared.css, Pre-Annotate Auto-Labeller, annotate/_page.css, Candidate Queue Table, Windowed Pagination

### Community 80 - "Annotate Save Preview JS"
Cohesion: 0.30
Nodes (9): closePreview(), closePreviewOnBackdrop(), confirmSave(), pfHandleAddInput(), previewKeyHandler(), renderPreviewContent(), saveAnnotations(), showSavePreview() (+1 more)

### Community 81 - "Annotate UI Extras JS"
Cohesion: 0.23
Nodes (7): closeHelp(), closeHelpOnBackdrop(), closeHelpOnEscape(), draftStyle, onDrag(), openHelp(), stopDrag()

### Community 83 - "Feedback Loop (data)"
Cohesion: 0.23
Nodes (6): FeedbackLoopSystem, 💅 The ULTIMATE Learning System without Fine-tuning! This fabulous system learns…, 💾 Save EVERY extraction result for learning!, 💡 Suggest improved patterns based on learning!, Load learned patterns, Update and save statistics

### Community 84 - "Marker PDF Extractor"
Cohesion: 0.20
Nodes (7): MarkerExtractor, Extract text from PDF using Marker with OCR fallback Args: file_path: Path to…, 📄 Marker-powered PDF extractor! Converts PDFs to high-quality markdown for…, Get statistics about the extracted markdown text Args: text: Extracted markdown…, Initialize Marker PDF extractor with OCR fallback, Initialize OCR engine for fallback extraction, test_marker()

### Community 85 - "AiMerlion Eval Scorer"
Cohesion: 0.35
Nodes (9): _absent(), aggregate_cards(), _flatten(), _is_derived(), load_cases(), main(), _norm(), run_extractor() (+1 more)

### Community 86 - "Classification Routes"
Cohesion: 0.29
Nodes (7): annotate(), api_preview_before_save(), api_classify(), api_save_classification(), route, Function/industry classification: auto-classify and manual save., ResumeClassifier

### Community 87 - "Fine-tuned Extractor (archive)"
Cohesion: 0.24
Nodes (6): AIExtractorFineTuned, Parse JSON from model response., Optimized AI Extractor using YOUR fine-tuned model., Use AI to validate and fill missing fields., Load the fine-tuned model., Extract all fields using your fine-tuned model.

### Community 89 - "Pattern Learning (core)"
Cohesion: 0.22
Nodes (6): PatternLearningSystem, 🧠 Learn and suggest new patterns based on corrections!, 🔍 Analyze common extraction failures, 🗝️ Generate a key for grouping similar patterns, 💡 Suggest how to fix a common pattern, 🎯 Generate new regex patterns based on successful corrections

### Community 90 - "JSONL to JSON"
Cohesion: 0.35
Nodes (10): build_payload(), main(), parse_args(), positive_indent(), print_summary(), Namespace, Path, jsonl_to_json.py - Convert JSONL into structured JSON with a tiny ASCII CLI.… (+2 more)

### Community 91 - "ShareGPT Training Prep"
Cohesion: 0.25
Nodes (10): build_golden_output(), format_as_sharegpt(), load_annotated_resumes(), main(), print_quality_report(), prepare_training_data.py FAIRY CODEMOTHER'S LLM TRAINING DATA GENERATOR Bridges…, Build the ideal JSON output merging annotations + structured data., Format one training example as ShareGPT conversation for Unsloth. (+2 more)

### Community 92 - "Pattern Learning (data)"
Cohesion: 0.22
Nodes (6): PatternLearningSystem, 🧠 Learn and suggest new patterns based on corrections!, 🔍 Analyze common extraction failures, 🗝️ Generate a key for grouping similar patterns, 💡 Suggest how to fix a common pattern, 🎯 Generate new regex patterns based on successful corrections

### Community 93 - "Skills Regex Extraction"
Cohesion: 0.18
Nodes (5): 🏅 CMFAS Certification Expander - Singapore Financial Industry Certifications…, 🎯 Extract skills from NESTED CATEGORIES common in Singapore resumes! Handles…, 🎯 FAIRY CODEMOTHER'S ULTIMATE SKILLS EXTRACTOR v3.0! 💅 Enhanced to capture…, 📧 FAIRY CODEMOTHER'S TECHNICAL SKILL DETECTOR v6.0! 💻 Covers ALL job types from…, 💅 FAIRY CODEMOTHER'S SOFT SKILL DETECTOR v6.0! 🌐Ÿ The interpersonal MAGIC that…

### Community 94 - "BERT Entry Grouping"
Cohesion: 0.18
Nodes (7): first_pos(), first_pos(), EducationEntry, Group TITLE / COMPANY / WORK_DATE entities into WorkEntry records. Strategy:…, Group INSTITUTION / MAJOR entities into EducationEntry records. Each…, WorkEntry, section_text()

### Community 96 - "Annotation App Entry"
Cohesion: 0.24
Nodes (6): close_db(), main(), teardown_appcontext, annotation/app.py — NER annotation tool: Flask app, config, shared NER…, Route modules; importing each registers its routes on annotation.app.app., Launcher kept for old habits: python annotation_tool.py == python -m annotation.

### Community 97 - "IAA Routes"
Cohesion: 0.36
Nodes (9): get_raw_text_for_candidate(), api_iaa_annotations(), api_iaa_annotators(), api_iaa_compute(), api_iaa_dashboard(), api_iaa_docs(), api_iaa_save(), route (+1 more)

### Community 98 - "Annotate Page Markup"
Cohesion: 0.24
Nodes (9): Annotator Name Prompt, Classification & Skills Modal, Annotation Edge Case Guidelines, Edge Case Analysis Modal, Entity Palette, Annotation Help Manual Modal, IAA Dashboard Modal (Cohen's Kappa, F1), Save Preview Modal (+1 more)

### Community 99 - "Section to JSON (archive)"
Cohesion: 0.24
Nodes (5): 🎯 Extract data with proper field mapping! Returns formatted dict + whether AI…, 🆘 EMERGENCY FALLBACK: Extract raw text content from a section. Used when…, 🎨 Format skills for CSV export Combines hard + soft skills into readable format…, 💼 Format work experience for CSV export Creates readable summary of jobs WITH…, 🎓 Format education for CSV export Creates readable summary of education entries…

### Community 101 - "Correction Reports (core)"
Cohesion: 0.22
Nodes (5): 🔧 Save manual corrections for pattern learning!, 📊 Get accuracy statistics for each field!, 📈 Generate a FABULOUS improvement report!, 📤 Export data for potential future fine-tuning!, Load existing corrections

### Community 102 - "LoRA Fine-tune & Merge"
Cohesion: 0.24
Nodes (6): datasets, jsonlines, LoRA Fine-Tuning Script for Resume Extraction Stable version for RTX 3060 (12GB…, peft, torch, transformers

### Community 103 - "Degree Normalization"
Cohesion: 0.27
Nodes (6): DegreeResult, _extract_program_duration(), _has_honours(), _normalize_lookup_key(), _strip_honours_and_duration(), rapidfuzz

### Community 104 - "Phone Extraction (archive)"
Cohesion: 0.28
Nodes (4): 🤖 Use AI to validate regex results and extract missing fields! This is our…, 📱 ENHANCED Phone extraction with VERTICAL number support! Now handles those…, 🔧 Fix vertical phone numbers like: (090) 6074-6688, 📱 Standardize phone to Japanese or International format Remove + from…

### Community 106 - "Content Bank Stats"
Cohesion: 0.33
Nodes (8): analyze(), bar(), load_jsonl(), main(), Path, bank_stats.py 💎✨ FAIRY CODEMOTHER'S DIVERSITY STATS ANALYZER ✨💎 Reads…, Return a horizontal bar like ████████░░░░░░░, section_header()

### Community 107 - "Schema Conformance"
Cohesion: 0.47
Nodes (8): as_list(), main(), norm_education(), norm_experience(), pick(), conform_to_schema.py - Force any resume record onto the CONFIRMED schema.…, Coerce a value to a list. Strings get split on , / ; -> [] if empty., to_schema()

### Community 108 - "Hallucination Triage"
Cohesion: 0.36
Nodes (8): extract_json(), in_resume(), is_empty(), main(), norm(), hallucination_triage.py — turn the scary "24 hallucinations" into a real…, Flatten a field value into checkable strings., values_of()

### Community 111 - "NER & Classifier Trainers"
Cohesion: 0.31
Nodes (3): ClassifierTrainer, main(), NERTrainer

### Community 112 - "README Architecture"
Cohesion: 0.22
Nodes (9): AiMerlion README, USE_MARKER_PDF / USE_AI_EXTRACTION Feature Flags, Hybrid Extraction Strategy (AI-first + Regex-first), OCR Fallback Text Extraction, FAST_MODEL / SMART_MODEL Ollama Config, Project Structure (code grouped by task), UltimateResumeExtractor, GGUF Export for Ollama (+1 more)

### Community 113 - "Annotate Panels JS"
Cohesion: 0.57
Nodes (7): closeInspector(), inspectorEscapeHandler(), openBIOModal(), openEdgeModal(), openInspector(), openLabelsModal(), switchTab()

### Community 114 - "Queue Export JS"
Cohesion: 0.46
Nodes (6): closeExportModal(), confirmExport(), exportKeyHandler(), exportProfiles(), exportTrainingData(), openExportModal()

### Community 115 - "Queue Stats JS"
Cohesion: 0.46
Nodes (6): closeStats(), closeStatsOnBackdrop(), closeStatsOnEscape(), escapeHtml(), openStats(), renderStats()

### Community 116 - "DOB & Contact (archive)"
Cohesion: 0.25
Nodes (3): 🔍 Find the area where contact information is clustered Email, phone, and DOB…, 🎂 DOB Detective - Now searches near other contact info! ALWAYS returns YYYY-MM-…, Extract DOB from given text section

### Community 117 - "Interactive Correction (core)"
Cohesion: 0.36
Nodes (4): InteractiveCorrectionSystem, 💖 Interactive system for correcting extractions! Makes learning from mistakes…, 👀 Review and optionally correct extraction results, 🔧 Correct individual fields

### Community 118 - "Correction Reports (data)"
Cohesion: 0.29
Nodes (4): 📊 Get accuracy statistics for each field!, 📈 Generate a FABULOUS improvement report!, 📤 Export data for potential future fine-tuning!, Load existing corrections

### Community 119 - "Correction Learning (data)"
Cohesion: 0.25
Nodes (4): 🔧 Save manual corrections for pattern learning!, 🧠 Learn patterns from corrections!, 🔍 Extract hints from context around the value, Save learned patterns

### Community 120 - "Interactive Correction (data)"
Cohesion: 0.36
Nodes (4): InteractiveCorrectionSystem, 💖 Interactive system for correcting extractions! Makes learning from mistakes…, 👀 Review and optionally correct extraction results, 🔧 Correct individual fields

### Community 121 - "SG Institution Normalizer"
Cohesion: 0.39
Nodes (3): Path, SGInstitutionNormalizer, InstitutionResult

### Community 125 - "Queue Page Template"
Cohesion: 0.29
Nodes (7): IAA Mode Banner (Annotator B), index.html (annotation queue), Annotator Manager Modal (A/B roles), Annotator Tracker Modal, Global IAA Mode Toggle, Talent Profile Export (CSV/JSON), Annotation Stats Dashboard Modal

### Community 126 - "Name Extraction (archive)"
Cohesion: 0.29
Nodes (3): 🔍 ULTRA STRICT name validation - NO job titles allowed!, Extract English names only, Extract Japanese names only

### Community 127 - "Folder Name Extraction"
Cohesion: 0.29
Nodes (3): Validate a name AFTER extraction to catch garbage like email usernames, email…, Extract name from folder name like "43228_Suhana Binte Salim" or "108_Mr ATWAL…, 🆕 NEW: Format list fields for CSV export Handles both lists and strings…

### Community 128 - "Performance Monitor (core)"
Cohesion: 0.29
Nodes (4): PerformanceMonitor, 📊 Monitor extraction performance over time!, 📈 Track performance metrics for a batch, 📊 Generate a performance report over time

### Community 129 - "Performance Monitor (data)"
Cohesion: 0.29
Nodes (4): PerformanceMonitor, 📊 Monitor extraction performance over time!, 📈 Track performance metrics for a batch, 📊 Generate a performance report over time

### Community 130 - "Index Migration"
Cohesion: 0.38
Nodes (6): get_existing_indexes(), get_table_stats(), migrate(), migrate_indexes.py — 💅✨ Fairy Codemother's Database Glow-Up Script ✨💅 One-time…, Return a set of existing index names in the database., Return row counts for key tables (for context in the report).

### Community 131 - "Optimized Prompts"
Cohesion: 0.29
Nodes (6): get_optimized_prompt(), # TODO: Copy the prompt from strategy_1_international_priority method, # TODO: Copy the prompt from strategy_1_header_focus method, # TODO: Copy the prompt from strategy_1_simple method, # TODO: Copy the prompt from strategy_1_format_aware method, Get the optimized prompt for a specific field.

### Community 132 - "Normalizer Test Fixtures"
Cohesion: 0.33
Nodes (6): fixture, pytest, tempfile, db_path(), norm(), Path

### Community 133 - "Dataset Split"
Cohesion: 0.33
Nodes (3): Splits a JSONL file into training and validation sets. Args: input_file (str):…, split_dataset(), random

### Community 134 - "NER Torch Dataset"
Cohesion: 0.33
Nodes (3): Dataset, ResumeNERDataset, Tensor

### Community 135 - "Schema Remap & Skill Cleanup"
Cohesion: 0.33
Nodes (3): 🎯 Map the internal extraction dict (lowercase, snake_case) to the CANONICAL…, 🧹 Reject sentence fragments, section headers, dates, broken parens. Keeps real…, 🏅 Reassemble fragmented certifications into full names. Example input…

### Community 138 - "Resume Check"
Cohesion: 0.70
Nodes (4): find_resume_files(), generate_report(), identify_language_and_format(), main()

### Community 139 - "Experience Dedup"
Cohesion: 0.40
Nodes (3): norm(), Drop 'summary' work-experience entries: a date-anchored line that gives only a…, 🚫 Anti-hallucination check: True only if `value` (a name/email the AI returned)…

### Community 144 - "List Resumes"
Cohesion: 0.83
Nodes (3): find_resume_files(), generate_report(), main()

### Community 146 - "Classifier Reports"
Cohesion: 0.50
Nodes (4): Function Classification Report, Function classifier (accuracy 0.5455), Industry Classification Report, Industry classifier (accuracy 0.80)

### Community 148 - "Classification DB Teardown"
Cohesion: 0.67
Nodes (3): close_db(), teardown_appcontext, Close the DB connection when the request context ends.

### Community 149 - "JSON Jinja Filter"
Cohesion: 0.67
Nodes (3): from_json_filter(), Jinja2 filter to parse a JSON string inside a template. Used to parse…, template_filter

## Knowledge Gaps
- **43 isolated node(s):** `Diagnostic case template (model_output, ground_truth, field_evaluation)`, `Blackwell eval-path cross-entropy patch`, `Curriculum Training Plan (Stages 0-5)`, `Reasoner (Llama 3.2 3B) parallel track`, `Teacher model Qwen 2.5 32B + API for hard cases` (+38 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 904 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **44 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `annotate()` connect `Classification Routes` to `Resume Exporter & Role ML`, `IAA Routes`, `Annotation Queue Routes`, `Annotate Page Template`?**
  _High betweenness centrality (0.121) - this node is a cross-community bridge._
- **Why does `UltimateResumeExtractor` connect `UltimateResumeExtractor (archive)` to `Section to JSON (archive)`, `Pipeline Entry & Config`, `Document Parser`, `Phone Extraction (archive)`, `OCR Init (archive)`, `Mega-regex Extraction (archive)`, `AIExtractor Ollama Calls`, `DOB & Contact (archive)`, `Batch Processing (archive)`, `Name Extraction (archive)`, `File Processing (archive)`?**
  _High betweenness centrality (0.093) - this node is a cross-community bridge._
- **Why does `AIExtractor` connect `AIExtractor Ollama Calls` to `UltimateResumeExtractor (archive)`, `Shared Stdlib Imports`, `Deep Field Extraction`, `Pipeline Entry & Config`, `Schema Remap & Skill Cleanup`, `Experience Dedup`, `Experience Regex Extraction`, `Lite Evaluation`, `Comprehensive Extraction Tests`, `Extraction Validation`, `Language Extraction`, `OCR Init (core)`, `Education Regex Extraction`, `UltimateResumeExtractor Files`, `Header Field Extraction`, `Skills Regex Extraction`?**
  _High betweenness centrality (0.083) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `AIExtractor` (e.g. with `UltimateResumeExtractor` and `UltimateResumeExtractor`) actually correct?**
  _`AIExtractor` has 6 INFERRED edges - model-reasoned connections that need verification._
- **Are the 3 inferred relationships involving `UltimateResumeExtractor` (e.g. with `HybridExtractor` and `AIExtractor`) actually correct?**
  _`UltimateResumeExtractor` has 3 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Diagnostic case template (model_output, ground_truth, field_evaluation)`, `Blackwell eval-path cross-entropy patch`, `Curriculum Training Plan (Stages 0-5)` to the rest of the system?**
  _43 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Run Comparison & Audits` be split into smaller, more focused modules?**
  _Cohesion score 0.062456140350877196 - nodes in this community are weakly interconnected._