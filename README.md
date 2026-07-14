# Natural Language Based Hierarchical Task Planning Using Logic-Based Reasoning

## Overview

This project presents a framework for converting natural language instructions into structured and executable task plans using Hierarchical Task Trees (HTT) and Symbolic Constraint Linear Temporal Logic (SC-LTL). The framework combines Large Language Models (LLMs) with formal logic to generate, validate, and execute task plans.

The system first converts natural language instructions into a Hierarchical Task Tree (HTT), extracts temporal dependencies between tasks, generates SC-LTL specifications, and produces executable plans using both logic-based and imperative planning approaches. Finally, both approaches are evaluated and compared using execution time and planning metrics.

---

## Key Features

- Natural language task specification
- Hierarchical Task Tree (HTT) generation
- Temporal relation extraction
- SC-LTL formula generation
- Imperative planning
- Symbolic state execution
- Plan evaluation and comparison
- Execution time analysis

---

## System Workflow

```text
Natural Language Input
          │
          ▼
HTT Generation
          │
          ▼
Temporal Relation Extraction
          │
          ▼
SC-LTL Conversion
          │
     ┌────┴────┐
     ▼         ▼
SC-LTL      Imperative
Planning     Planning
     └────┬────┘
          ▼
Plan Execution
          │
          ▼
Evaluation & Comparison
```

---

## Project Structure

```
Natural-Language-Hierarchical-Task-Planning
│
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
│
├── src/
│
├── input/
│
├── prompts/
│
├── outputs/
│
├── images/
│
└── docs/
```

---

## Technologies Used

- Python 3
- Ollama
- Mistral 7B
- NetworkX
- Matplotlib
- Graphviz
- NumPy
- Pandas

---

## Installation

### Clone the repository

```bash
git clone https://github.com/<your-username>/Natural-Language-Hierarchical-Task-Planning.git
```

```bash
cd Natural-Language-Hierarchical-Task-Planning
```

---

### Install Python dependencies

```bash
pip install -r requirements.txt
```

---

### Install Ollama

Download and install Ollama:

https://ollama.com/download

---

### Pull the Mistral model

```bash
ollama pull mistral
```

---

## Running the Project

```bash
python src/main.py
```

---

## Example Input

```
Place plates in the lower rack.
Then place cups in the upper rack.
```

---

## Example Output

The framework generates:

- Hierarchical Task Tree (HTT)
- Temporal relations
- SC-LTL formulas
- Imperative execution plan
- Symbolic execution states
- Evaluation metrics

---

## Evaluation

The generated plans are evaluated using:

- Plan Completion
- Task Completion
- Object Coverage
- Ordering Accuracy
- Temporal Consistency
- Dependency Satisfaction
- Time Complexity

The execution time of the logic-based planner is also compared with the imperative planner.

---

## Applications

- Robotic task planning
- Intelligent automation
- Workflow planning
- Human-robot interaction
- Smart manufacturing

---

## Future Work

- Multi-agent planning
- Dynamic task replanning
- Real robot integration
- Support for additional temporal logics

---

## Third-Party Dependencies

This project uses:

- Ollama for local LLM inference.
- Mistral 7B as the Large Language Model.

These components are distributed under their respective licenses.

---

## Author

**Vijayachandran I**

M.Tech – Information Technology

College of Engineering, Guindy-Anna University

---

## License

This project is licensed under the MIT License.