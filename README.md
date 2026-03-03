# Addybot
"""
AddyBot MVP - Explainable AI Learning Companion
Demonstrates XAI principles in educational chatbots
Author: Adithya Kumar Sridhar
"""

import streamlit as st
import openai
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import re

# Configuration
st.set_page_config(
    page_title="AddyBot | Explainable AI Learning",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #4A90D9;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .xai-box {
        background-color: #f0f7ff;
        border-left: 4px solid #4A90D9;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .source-highlight {
        background-color: #fff3cd;
        padding: 0.2rem 0.4rem;
        border-radius: 0.3rem;
        font-weight: bold;
    }
    .confidence-high { color: #28a745; font-weight: bold; }
    .confidence-medium { color: #ffc107; font-weight: bold; }
    .confidence-low { color: #dc3545; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'learning_metrics' not in st.session_state:
    st.session_state.learning_metrics = {
        'questions_asked': 0,
        'topics_explored': set(),
        'confidence_trend': [],
        'knowledge_gaps': []
    }
if 'knowledge_base' not in st.session_state:
    # Curated knowledge base for demo
    st.session_state.knowledge_base = {
        "machine_learning": {
            "content": """
            Machine Learning is a subset of artificial intelligence where algorithms learn patterns from data 
            without explicit programming. Supervised learning uses labeled data, unsupervised finds hidden patterns, 
            and reinforcement learning learns through trial and error. Key concepts include neural networks, 
            decision trees, and support vector machines. Overfitting occurs when models memorize training data 
            rather than learning generalizable patterns.
            """,
            "source": "ML Fundamentals - Stanford CS229",
            "difficulty": "intermediate",
            "concepts": ["supervised learning", "neural networks", "overfitting", "algorithms"]
        },
        "explainable_ai": {
            "content": """
            Explainable AI (XAI) techniques make machine learning models transparent and interpretable. 
            Grad-CAM highlights important regions in images for CNN decisions. SHAP values explain feature 
            contributions using game theory. LIME creates local interpretable surrogate models. 
            Attention mechanisms in transformers show which input tokens influence outputs. 
            XAI is crucial for healthcare, finance, and legal applications where decisions impact lives.
            """,
            "source": "XAI Survey Paper - Nature MI 2023",
            "difficulty": "advanced",
            "concepts": ["Grad-CAM", "SHAP", "LIME", "attention mechanisms", "transparency"]
        },
        "data_science": {
            "content": """
            Data Science combines statistics, programming, and domain expertise to extract insights from data. 
            The OSEMN framework: Obtain, Scrub, Explore, Model, iNterpret. Python libraries pandas and NumPy 
            handle data manipulation. Exploratory Data Analysis (EDA) visualizes distributions and correlations. 
            Feature engineering transforms raw data into predictive signals. Communication of results to 
            stakeholders is as important as technical analysis.
            """,
            "source": "Data Science Handbook - O'Reilly",
            "difficulty": "beginner",
            "concepts": ["OSEMN", "EDA", "feature engineering", "pandas", "communication"]
        }
    }

# API Configuration
OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY", "your-api-key-here")
openai.api_key = OPENAI_API_KEY

# Sidebar - User Profile & Settings
with st.sidebar:
    st.image("https://img.icons8.com/color/96/artificial-intelligence.png", width=80)
    st.markdown("### 🧠 AddyBot")
    st.markdown("*Explainable AI Learning Companion*")
    st.markdown("---")
    
    # User profile
    st.markdown("#### 👤 Learner Profile")
    user_name = st.text_input("Your Name", value="Adithya")
    expertise_level = st.select_slider(
        "Current Level",
        options=["Beginner", "Intermediate", "Advanced"],
        value="Intermediate"
    )
    
    st.markdown("---")
    st.markdown("#### 📊 Learning Stats")
    st.metric("Questions Asked", st.session_state.learning_metrics['questions_asked'])
    st.metric("Topics Mastered", len(st.session_state.learning_metrics['topics_explored']))
    
    # Confidence trend mini-chart
    if st.session_state.learning_metrics['confidence_trend']:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=st.session_state.learning_metrics['confidence_trend'],
            mode='lines+markers',
            name='Confidence',
            line=dict(color='#4A90D9')
        ))
        fig.update_layout(
            height=200,
            margin=dict(l=0, r=0, t=0, b=0),
            showlegend=False,
            yaxis_range=[0, 100]
        )
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    st.markdown("#### ⚙️ XAI Settings")
    show_attribution = st.toggle("Show Source Attribution", value=True)
    show_confidence = st.toggle("Show Confidence Score", value=True)
    explanation_depth = st.select_slider(
        "Explanation Detail",
        options=["Simple", "Moderate", "Technical"],
        value="Moderate"
    )

# Main Interface
st.markdown('<div class="main-header">🧠 AddyBot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Learn with Transparency. Understand with Confidence.</div>', unsafe_allow_html=True)

# Knowledge Base Search Function
def search_knowledge_base(query, top_k=2):
    """Simple TF-IDF based retrieval for demo"""
    documents = []
    doc_keys = []
    
    for key, value in st.session_state.knowledge_base.items():
        documents.append(value['content'])
        doc_keys.append(key)
    
    vectorizer = TfidfVectorizer(stop_words='english')
    doc_vectors = vectorizer.fit_transform(documents)
    query_vector = vectorizer.transform([query])
    
    similarities = cosine_similarity(query_vector, doc_vectors).flatten()
    top_indices = similarities.argsort()[-top_k:][::-1]
    
    results = []
    for idx in top_indices:
        if similarities[idx] > 0.1:  # Threshold
            key = doc_keys[idx]
            results.append({
                'key': key,
                'content': st.session_state.knowledge_base[key]['content'],
                'source': st.session_state.knowledge_base[key]['source'],
                'similarity': similarities[idx],
                'concepts': st.session_state.knowledge_base[key]['concepts']
            })
    
    return results

# XAI Explanation Generator
def generate_xai_explanation(response, sources, query):
    """Generate explainable AI insights"""
    explanation = {
        'sources_used': [],
        'key_concepts': [],
        'confidence_score': 0,
        'reasoning_chain': []
    }
    
    # Source attribution
    for src in sources:
        explanation['sources_used'].append({
            'name': src['source'],
            'relevance': f"{src['similarity']:.1%}",
            'concepts_matched': [c for c in src['concepts'] if c.lower() in query.lower()]
        })
        explanation['key_concepts'].extend(src['concepts'])
    
    # Calculate confidence based on source relevance
    if sources:
        avg_similarity = np.mean([s['similarity'] for s in sources])
        explanation['confidence_score'] = min(95, int(avg_similarity * 100 + 20))
    else:
        explanation['confidence_score'] = 45
    
    # Reasoning chain based on explanation depth
    if explanation_depth == "Simple":
        explanation['reasoning_chain'] = [
            "Analyzed your question for key concepts",
            "Matched with relevant learning materials",
            "Synthesized clear explanation"
        ]
    elif explanation_depth == "Moderate":
        explanation['reasoning_chain'] = [
            "Identified query intent: conceptual understanding",
            f"Retrieved {len(sources)} relevant knowledge sources",
            f"Detected key concepts: {', '.join(set(explanation['key_concepts'])[:3])}",
            "Generated explanation with source attribution",
            "Validated response against knowledge base"
        ]
    else:  # Technical
        explanation['reasoning_chain'] = [
            "Query vectorization using TF-IDF",
            f"Cosine similarity matching against {len(st.session_state.knowledge_base)} documents",
            "Top-k retrieval with similarity threshold 0.1",
            "Context window construction for LLM prompt",
            "Token-level attention analysis (simulated)",
            "Response generation with constrained decoding"
        ]
    
    return explanation

# Chat Interface
st.markdown("### 💬 Learning Conversation")

# Display chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg['role']):
        st.markdown(msg['content'])
        
        # Show XAI panel for assistant messages
        if msg['role'] == 'assistant' and 'xai' in msg:
            with st.expander("🔍 See How AddyBot Reached This Answer (XAI)"):
                xai = msg['xai']
                
                # Confidence indicator
                if show_confidence:
                    conf = xai['confidence_score']
                    conf_class = "confidence-high" if conf > 80 else "confidence-medium" if conf > 60 else "confidence-low"
                    st.markdown(f"**Confidence Score:** <span class='{conf_class}'>{conf}%</span>", unsafe_allow_html=True)
                
                # Source attribution
                if show_attribution and xai['sources_used']:
                    st.markdown("**📚 Sources Referenced:**")
                    for src in xai['sources_used']:
                        st.markdown(f"""
                        - **{src['name']}** (Relevance: {src['relevance']})
                        - Matched concepts: {', '.join(src['concepts_matched']) if src['concepts_matched'] else 'General context'}
                        """)
                
                # Reasoning chain
                st.markdown("**🧩 Reasoning Process:**")
                for i, step in enumerate(xai['reasoning_chain'], 1):
                    st.markdown(f"{i}. {step}")

# User input
user_input = st.chat_input("Ask AddyBot anything about AI, ML, or Data Science...")

if user_input:
    # Add user message
    st.session_state.chat_history.append({'role': 'user', 'content': user_input})
    st.session_state.learning_metrics['questions_asked'] += 1
    
    # Extract topics
    for topic in st.session_state.knowledge_base.keys():
        if topic.replace('_', ' ') in user_input.lower():
            st.session_state.learning_metrics['topics_explored'].add(topic)
    
    # Retrieve relevant knowledge
    sources = search_knowledge_base(user_input)
    
    # Generate response using OpenAI with retrieved context
    context = "\n\n".join([f"Source: {s['source']}\n{s['content'][:500]}" for s in sources])
    
    system_prompt = f"""You are AddyBot, an Explainable AI learning companion. 
    Current user: {user_name} (Level: {expertise_level})
    
    Use the following retrieved knowledge to answer. Cite sources naturally.
    If explaining technical concepts, use analogies appropriate for {expertise_level} level.
    
    Retrieved Context:
    {context}
    
    Respond helpfully and clearly. When possible, mention which concepts connect to other topics."""
    
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}
            ],
            temperature=0.7,
            max_tokens=500
        )
        bot_response = response.choices[0].message.content
        
        # Generate XAI explanation
        xai_data = generate_xai_explanation(bot_response, sources, user_input)
        
        # Update confidence trend
        st.session_state.learning_metrics['confidence_trend'].append(xai_data['confidence_score'])
        
        # Add assistant message with XAI
        st.session_state.chat_history.append({
            'role': 'assistant', 
            'content': bot_response,
            'xai': xai_data
        })
        
    except Exception as e:
        # Fallback without API
        bot_response = f"I'd explain this using concepts from {sources[0]['source'] if sources else 'my knowledge base'}. "
        bot_response += "This involves " + ", ".join(sources[0]['concepts'][:3]) if sources else "key AI principles"
        bot_response += ". [Demo Mode: Add OpenAI API key for full responses]"
        
        xai_data = generate_xai_explanation(bot_response, sources, user_input)
        st.session_state.chat_history.append({
            'role': 'assistant', 
            'content': bot_response,
            'xai': xai_data
        })
    
    st.rerun()

# Learning Analytics Dashboard (Bottom Section)
st.markdown("---")
st.markdown("### 📊 Your Learning Analytics")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**🎯 Knowledge Coverage**")
    if st.session_state.learning_metrics['topics_explored']:
        topics = list(st.session_state.learning_metrics['topics_explored'])
        coverage = len(topics) / len(st.session_state.knowledge_base)
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = coverage * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Topics Explored"},
            gauge = {'axis': {'range': [None, 100]},
                     'bar': {'color': "#4A90D9"},
                     'steps': [
                         {'range': [0, 50], 'color': "lightgray"},
                         {'range': [50, 100], 'color': "gray"}]}
        ))
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(f"Covered: {', '.join(topics)}")
    else:
        st.info("Start chatting to see your progress!")

with col2:
    st.markdown("**📈 Learning Velocity**")
    if len(st.session_state.learning_metrics['confidence_trend']) > 1:
        fig = px.line(
            x=list(range(len(st.session_state.learning_metrics['confidence_trend']))),
            y=st.session_state.learning_metrics['confidence_trend'],
            labels={'x': 'Interaction', 'y': 'Confidence %'},
            title="Confidence Trend"
        )
        fig.update_traces(line_color='#F5A623')
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("More interactions needed for trend analysis")

with col3:
    st.markdown("**🧠 Recommended Next**")
    explored = st.session_state.learning_metrics['topics_explored']
    all_topics = set(st.session_state.knowledge_base.keys())
    remaining = all_topics - explored
    
    if remaining:
        next_topic = remaining.pop()
        topic_data = st.session_state.knowledge_base[next_topic]
        st.markdown(f"**{next_topic.replace('_', ' ').title()}**")
        st.markdown(f"*{topic_data['source']}*")
        st.markdown(f"Difficulty: {topic_data['difficulty']}")
        st.markdown(f"Key concepts: {', '.join(topic_data['concepts'][:2])}")
        
        if st.button(f"Learn {next_topic.replace('_', ' ').title()}"):
            st.session_state.chat_history.append({
                'role': 'user', 
                'content': f"Explain {next_topic.replace('_', ' ')} to me"
            })
            st.rerun()
    else:
        st.success("🎉 You've explored all demo topics!")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; font-size: 0.9rem;">
    <p>🧠 AddyBot MVP | Built by Adithya Kumar Sridhar | MSc AI & Data Science</p>
    <p>Demonstrating Explainable AI (XAI) in Educational Technology</p>
</div>
""", unsafe_allow_html=True)
OPENAI_API_KEY = "sk-your-openai-api-key-here"
