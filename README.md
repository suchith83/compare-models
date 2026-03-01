# Gemma 3 Model Evaluation & Comparison Framework

A comprehensive evaluation framework for comparing and analyzing Google's Gemma 3 model family performance across various tasks and benchmarks.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Model Comparison](#model-comparison)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Evaluation Metrics](#evaluation-metrics)
- [Benchmarks](#benchmarks)
- [Results & Analysis](#results--analysis)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project provides a systematic approach to evaluate and compare different variants of the Gemma 3 model family, including:

- **Gemma 3 2B** - Lightweight model for edge deployment
- **Gemma 3 9B** - Balanced performance and efficiency
- **Gemma 3 27B** - High-performance variant

The framework enables comprehensive testing across multiple dimensions including accuracy, latency, throughput, memory usage, and task-specific performance.

## ✨ Features

- 🔄 **Multi-Model Support**: Evaluate multiple Gemma 3 variants simultaneously
- 📊 **Comprehensive Metrics**: Track accuracy, latency, throughput, memory usage, and more
- 🎯 **Multiple Benchmarks**: Support for standard NLP benchmarks and custom tasks
- 📈 **Visualization**: Generate comparison charts and performance graphs
- 💾 **Result Persistence**: Save and load evaluation results for analysis
- 🔧 **Configurable**: Easy-to-use YAML configuration for different evaluation scenarios
- 📝 **Detailed Reports**: Generate markdown and JSON reports

## 🔍 Model Comparison

### Gemma 3 Model Family Specifications

| Model | Parameters | Context Length | Quantization | Use Case | Memory (FP16) |
|-------|-----------|----------------|--------------|----------|---------------|
| Gemma 3 2B | 2 Billion | 8K tokens | 4-bit, 8-bit, FP16 | Edge devices, mobile | ~4 GB |
| Gemma 3 9B | 9 Billion | 8K tokens | 4-bit, 8-bit, FP16 | General purpose | ~18 GB |
| Gemma 3 27B | 27 Billion | 8K tokens | 4-bit, 8-bit, FP16 | High performance | ~54 GB |

### Performance Characteristics

| Feature | Gemma 3 2B | Gemma 3 9B | Gemma 3 27B |
|---------|-----------|-----------|------------|
| Inference Speed | ⚡⚡⚡ Fast | ⚡⚡ Medium | ⚡ Slower |
| Accuracy | ✓ Good | ✓✓ Better | ✓✓✓ Best |
| Resource Usage | 💚 Low | 💛 Medium | 🧡 High |
| Deployment | Edge/Cloud | Cloud | Cloud/On-Prem |

## 📦 Prerequisites

- Python 3.8 or higher
- CUDA 11.8+ (for GPU acceleration)
- At least 16GB RAM (32GB+ recommended for larger models)
- GPU with 8GB+ VRAM (24GB+ for 27B model)

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/suchith83/compare-models.git
cd compare-models
```

### 2. Create Virtual Environment

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n gemma-eval python=3.10
conda activate gemma-eval
```

### 3. Install Dependencies

```bash
# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other requirements
pip install -r requirements.txt
```

### 4. Install Transformers (with Gemma support)

```bash
pip install transformers>=4.38.0 accelerate>=0.26.0 sentencepiece
```

## ⚙️ Configuration

### Basic Configuration

Create a `config.yaml` file:

```yaml
models:
  - name: "gemma-3-2b"
    path: "google/gemma-3-2b"
    quantization: "8bit"
    
  - name: "gemma-3-9b"
    path: "google/gemma-3-9b"
    quantization: "8bit"
    
  - name: "gemma-3-27b"
    path: "google/gemma-3-27b"
    quantization: "4bit"

evaluation:
  tasks:
    - "question_answering"
    - "text_generation"
    - "summarization"
    - "code_generation"
  
  benchmarks:
    - "mmlu"
    - "hellaswag"
    - "gsm8k"
    - "humaneval"
  
  metrics:
    - "accuracy"
    - "f1_score"
    - "latency"
    - "throughput"
    - "memory_usage"

output:
  results_dir: "./results"
  save_format: ["json", "csv", "markdown"]
  generate_plots: true
```

### Authentication Setup

For accessing Gemma models from Hugging Face:

```bash
# Set your Hugging Face token
export HF_TOKEN="your_huggingface_token_here"

# Or use huggingface-cli
huggingface-cli login
```

## 📖 Usage

### Quick Start

```python
from gemma_evaluator import ModelEvaluator

# Initialize evaluator
evaluator = ModelEvaluator(config_path="config.yaml")

# Load models
evaluator.load_models()

# Run evaluation
results = evaluator.evaluate_all()

# Generate report
evaluator.generate_report(results, output_path="./results/evaluation_report.md")
```

### Command Line Usage

```bash
# Evaluate all models with default config
python evaluate.py --config config.yaml

# Evaluate specific model
python evaluate.py --model gemma-3-9b --tasks qa summarization

# Run specific benchmark
python evaluate.py --benchmark mmlu --models gemma-3-2b gemma-3-9b

# Compare models side-by-side
python compare.py --models gemma-3-2b gemma-3-9b gemma-3-27b

# Generate performance report
python report.py --results ./results/latest --format markdown
```

### Advanced Usage Examples

#### 1. Custom Task Evaluation

```python
from gemma_evaluator import ModelEvaluator, CustomTask

# Define custom task
custom_task = CustomTask(
    name="medical_qa",
    dataset="medical_questions.json",
    prompt_template="Question: {question}\nAnswer:",
    evaluation_metric="exact_match"
)

evaluator = ModelEvaluator()
evaluator.add_custom_task(custom_task)
results = evaluator.evaluate(task="medical_qa")
```

#### 2. Batch Inference Comparison

```python
from gemma_evaluator import BatchComparator

comparator = BatchComparator(
    models=["gemma-3-2b", "gemma-3-9b"],
    batch_sizes=[1, 4, 8, 16, 32]
)

# Compare throughput across batch sizes
throughput_results = comparator.compare_throughput()
comparator.plot_results(throughput_results, save_path="throughput_comparison.png")
```

#### 3. Memory Profiling

```python
from gemma_evaluator import MemoryProfiler

profiler = MemoryProfiler()
profiler.profile_model("gemma-3-27b", quantization="4bit")
profiler.generate_memory_report()
```

#### 4. Latency Benchmarking

```python
from gemma_evaluator import LatencyBenchmark

benchmark = LatencyBenchmark(
    models=["gemma-3-2b", "gemma-3-9b", "gemma-3-27b"],
    sequence_lengths=[128, 256, 512, 1024, 2048]
)

latency_results = benchmark.run()
benchmark.plot_latency_vs_sequence_length()
```

## 📊 Evaluation Metrics

### Performance Metrics

- **Accuracy**: Task-specific accuracy scores
- **F1 Score**: Harmonic mean of precision and recall
- **BLEU/ROUGE**: For generation and summarization tasks
- **Perplexity**: Language modeling performance

### Efficiency Metrics

- **Latency**: Time to first token and total generation time
- **Throughput**: Tokens per second
- **Memory Usage**: Peak GPU/CPU memory consumption
- **Energy Efficiency**: Power consumption (if available)

### Quality Metrics

- **Coherence**: Logical flow of generated text
- **Relevance**: Alignment with input prompt
- **Factuality**: Accuracy of factual statements
- **Safety**: Toxicity and bias scores

## 🎯 Benchmarks

### Supported Benchmarks

1. **MMLU (Massive Multitask Language Understanding)**
   - 57 subjects across STEM, humanities, social sciences
   - Multiple-choice format

2. **HellaSwag**
   - Common sense reasoning
   - Sentence completion tasks

3. **GSM8K**
   - Grade school math problems
   - Chain-of-thought reasoning

4. **HumanEval**
   - Code generation and evaluation
   - Python programming tasks

5. **TruthfulQA**
   - Factuality and truthfulness
   - Resistance to common misconceptions

6. **BBH (Big-Bench Hard)**
   - Challenging tasks from Big-Bench
   - 23 diverse tasks

### Running Benchmarks

```bash
# Run single benchmark
python benchmark.py --name mmlu --model gemma-3-9b

# Run all benchmarks
python benchmark.py --all --models gemma-3-2b gemma-3-9b gemma-3-27b

# Custom benchmark
python benchmark.py --custom --config custom_benchmark.yaml
```

## 📈 Results & Analysis

### Viewing Results

```bash
# List all evaluation runs
python results.py --list

# View specific run
python results.py --show run_20250430_123456

# Compare multiple runs
python results.py --compare run_1 run_2 run_3

# Export results
python results.py --export --format csv --output results.csv
```

### Generating Visualizations

```python
from gemma_evaluator import Visualizer

viz = Visualizer()

# Create comparison charts
viz.create_accuracy_comparison(results, save_path="accuracy_chart.png")
viz.create_latency_comparison(results, save_path="latency_chart.png")
viz.create_memory_comparison(results, save_path="memory_chart.png")

# Create comprehensive dashboard
viz.create_dashboard(results, save_path="dashboard.html")
```

## 🔧 Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

**Problem**: GPU runs out of memory when loading models

**Solutions**:
```python
# Use quantization
config = {
    "quantization": "4bit",  # or "8bit"
    "load_in_4bit": True,
    "bnb_4bit_compute_dtype": "float16"
}

# Enable CPU offloading
config["device_map"] = "auto"
config["max_memory"] = {0: "20GB", "cpu": "40GB"}

# Reduce batch size
config["batch_size"] = 1
```

#### 2. Slow Inference

**Problem**: Models running slower than expected

**Solutions**:
```bash
# Enable Flash Attention
pip install flash-attn --no-build-isolation

# Use torch.compile (PyTorch 2.0+)
export TORCH_COMPILE=1

# Optimize for inference
export CUDA_LAUNCH_BLOCKING=0
```

#### 3. Model Download Issues

**Problem**: Unable to download models from Hugging Face

**Solutions**:
```bash
# Check authentication
huggingface-cli whoami

# Re-login
huggingface-cli login --token YOUR_TOKEN

# Use mirror (if in restricted region)
export HF_ENDPOINT=https://hf-mirror.com
```

#### 4. Import Errors

**Problem**: Missing dependencies or version conflicts

**Solutions**:
```bash
# Upgrade transformers
pip install --upgrade transformers accelerate

# Check versions
python -c "import transformers; print(transformers.__version__)"

# Reinstall in clean environment
pip uninstall transformers accelerate
pip install transformers>=4.38.0 accelerate>=0.26.0
```

#### 5. Numerical Instabilities

**Problem**: NaN or Inf values during inference

**Solutions**:
```python
# Use mixed precision with caution
config["torch_dtype"] = "bfloat16"  # More stable than float16

# Increase numerical stability
config["epsilon"] = 1e-5
config["use_cache"] = True
```

### Performance Optimization Tips

1. **Use Appropriate Quantization**
   - 4-bit for maximum memory savings
   - 8-bit for balanced performance
   - FP16 for best accuracy

2. **Batch Processing**
   - Use largest batch size that fits in memory
   - Enable gradient checkpointing for larger batches

3. **Hardware Optimization**
   - Enable TensorFloat-32 on Ampere GPUs
   - Use CUDA graphs for static shapes
   - Enable cudNN autotuner

4. **Model Optimization**
   - Use Flash Attention for long sequences
   - Enable KV cache for autoregressive generation
   - Consider model distillation for deployment

### Debug Mode

```bash
# Enable verbose logging
export LOG_LEVEL=DEBUG
python evaluate.py --verbose

# Profile execution
python -m cProfile -o profile.stats evaluate.py
python -c "import pstats; p = pstats.Stats('profile.stats'); p.sort_stats('cumulative'); p.print_stats(20)"

# Memory profiling
python -m memory_profiler evaluate.py
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](CONTRIBUTING.md) for details.

### Development Setup

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Run linting
flake8 src/
black src/

# Run type checking
mypy src/
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Google for the Gemma model family
- Hugging Face for the Transformers library
- The open-source ML community

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/suchith83/compare-models/issues)
- **Discussions**: [GitHub Discussions](https://github.com/suchith83/compare-models/discussions)
- **Email**: suchithkoduru@gmail.com

## 📚 Additional Resources

- [Gemma Model Card](https://ai.google.dev/gemma)
- [Transformers Documentation](https://huggingface.co/docs/transformers)
- [Model Evaluation Best Practices](https://huggingface.co/docs/evaluate)

---

**Last Updated**: 2025-12-30

**Version**: 1.0.0

**Status**: Active Development
