# 🌱 JARNS — AI-Powered Plant Disease Detection & Agricultural Advisory System

## 📌 Overview

JARNS (Justified Agricultural Recommendation & Notification System) is an AI-powered agricultural intelligence platform designed to assist farmers through intelligent plant disease detection, continuously updated agricultural knowledge retrieval, and contextual treatment recommendations.

The system combines:

- Vision Transformers
- StreamRAG
- ICAR/IPM agricultural knowledge retrieval
- Soil health analysis
- Multilingual advisory generation

into a unified end-to-end agricultural advisory pipeline.

The primary objective of JARNS is to move beyond isolated image classification systems and build a more practical AI-assisted agricultural ecosystem capable of providing meaningful, continuously updated recommendations.

---

# ❗ Problem Statement

Traditional plant disease detection systems often suffer from several limitations:

- Static knowledge bases
- Outdated treatment information
- Lack of environmental context
- Limited regional adaptability
- Poor multilingual accessibility
- No real-time agricultural intelligence

Most academic disease classification projects stop at:

> “Predicting the disease label.”

However, real-world agricultural assistance requires:

- Actionable treatment recommendations
- Updated agricultural guidance
- Context-aware analysis
- Soil and environmental integration
- Farmer-friendly accessibility

JARNS was designed to address these limitations by integrating modern retrieval-augmented AI pipelines with computer vision-based disease analysis.

---

# 🎯 Core Objective

The primary objective of JARNS is to:

- Intelligently identify plant diseases
- Continuously retrieve updated agricultural knowledge
- Generate meaningful treatment recommendations
- Incorporate soil health and environmental context
- Improve accessibility through multilingual advisory systems

---

# 🧠 Why Vision Transformers Were Chosen

Vision Transformers were selected instead of traditional CNN architectures because plant disease identification often requires understanding both:

- Local visual patterns
- Broader contextual relationships across leaf regions

Unlike CNNs that primarily focus on local spatial features, Vision Transformers use self-attention mechanisms that help the model:

- Capture global feature relationships
- Improve contextual understanding
- Better analyze complex disease patterns
- Handle irregular lesion distribution effectively

This was especially important for diseases involving:

- Subtle discoloration
- Texture inconsistencies
- Overlapping visual symptoms
- Complex leaf deformation patterns

Vision Transformers also align better with modern scalable computer vision research.

---

# 🔄 Why StreamRAG Was Used

Traditional RAG systems rely heavily on static vector databases and periodic updates.

However, agricultural recommendations continuously evolve due to:

- Seasonal changes
- Regional farming variations
- Emerging treatment methods
- Updated agricultural research

To address this limitation, JARNS integrates StreamRAG to enable more dynamic and continuously updated agricultural retrieval.

This allows the system to:

- Retrieve newer agricultural recommendations
- Reduce stale advisory information
- Integrate continuously updated ICAR/IPM knowledge
- Improve retrieval adaptability

The goal was to build a system capable of evolving alongside agricultural information instead of remaining static.

---

# 🌾 Why ICAR/IPM Sources Were Integrated

The platform integrates agricultural knowledge sources inspired by:

- ICAR (Indian Council of Agricultural Research)
- IPM (Integrated Pest Management)

These sources were considered because they provide:

- Research-backed agricultural guidance
- Practical treatment recommendations
- Crop-specific disease management knowledge
- Regionally relevant agricultural insights

The retrieval pipeline transforms disease predictions into actionable agricultural recommendations.

---

# 🌡 Soil Health Integration

JARNS extends beyond image classification by incorporating environmental and soil health context.

The system considers parameters such as:

- Soil moisture
- Humidity
- Temperature
- pH levels

This helps generate recommendations that are more context-aware rather than purely disease-label dependent.

The objective was to simulate a more realistic agricultural decision-support workflow.

---

# ⚙️ System Architecture

JARNS integrates multiple AI components into a connected agricultural intelligence pipeline.

The system includes:

- Vision Transformer disease classification
- StreamRAG retrieval pipeline
- ICAR/IPM agricultural document integration
- Soil health parameter analysis
- LangChain orchestration
- Multilingual recommendation generation

---

# 🔬 AI/ML Pipeline

1. Farmer uploads a leaf image
2. Vision Transformer performs disease classification
3. Disease label is passed into the StreamRAG pipeline
4. ICAR/IPM agricultural knowledge is retrieved
5. Soil health parameters are analyzed
6. LangChain orchestrates retrieval and recommendation generation
7. Multilingual agricultural advisory is generated
8. Final recommendations are presented to the user

---

# 🚀 Key Features

- Vision Transformer-based disease classification
- ~97.6% disease classification accuracy
- StreamRAG-powered dynamic retrieval
- ICAR/IPM agricultural knowledge integration
- Soil health parameter analysis
- Multilingual recommendation generation
- Context-aware treatment recommendations
- End-to-end agricultural advisory pipeline

---

# 🛠 Tech Stack

## Frontend
- Streamlit

## AI/ML
- Vision Transformers
- StreamRAG
- LangChain
- Python
- Vector Embeddings
- Retrieval-Augmented Generation

## Knowledge Systems
- ICAR/IPM agricultural sources
- Dynamic retrieval pipeline

---

# 🌍 Real-World Impact

JARNS explores how AI systems can support agriculture through:

- Intelligent disease diagnosis
- Continuously updated recommendations
- Context-aware agricultural analysis
- Accessible multilingual advisory systems

Potential applications include:

- Smart farming support systems
- AI-assisted agricultural guidance
- Rural advisory platforms
- Intelligent crop monitoring ecosystems

The project focuses on practical AI integration for meaningful real-world agricultural assistance rather than isolated academic classification research.

---

# 🎥 Technical Walkthrough

This walkthrough demonstrates:

- Vision Transformer classification pipeline
- StreamRAG integration
- ICAR/IPM retrieval workflow
- Multilingual advisory generation
- Soil health parameter analysis
- End-to-end recommendation system

## 📺 Demo Video
https://www.youtube.com/watch?v=9vGi0UVQd_o

---

# ⚡ Challenges Faced

- Designing a continuously updated retrieval pipeline
- Integrating agricultural context with AI recommendations
- Managing retrieval relevance for rare disease cases
- Combining soil health analysis with disease prediction
- Structuring multilingual recommendation workflows
- Balancing retrieval quality and response efficiency

---

# 🔮 Future Improvements

- Real-time weather integration
- Drone-based crop monitoring
- Mobile deployment for farmers
- Reinforcement learning for adaptive recommendations
- Voice-based multilingual interaction
- Expanded crop and disease coverage
- Edge deployment for low-connectivity environments

---

# 📚 Research Direction

JARNS was developed as a research-oriented applied AI system exploring the intersection of:

- Computer Vision
- Retrieval-Augmented Generation
- Agricultural Intelligence
- Human-Centered AI
- Dynamic Knowledge Retrieval
- AI for Social Impact

The project emphasizes building scalable and adaptive AI systems capable of solving meaningful real-world agricultural challenges.
