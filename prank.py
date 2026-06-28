import tempfile
import os
from audio_recorder_streamlit import audio_recorder
import speech_recognition as sr
from deep_translator import GoogleTranslator
import io
from streamlit_float import *
import streamlit as st
from PIL import Image
import torch
#from transformers import AutoImageProcessor, AutoModelForImageClassification
import fitz
import re
import json
import google.generativeai as genai
from dotenv import load_dotenv
from chromadb import PersistentClient
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import logging
from chroma_connector import ChromaConnector
from vectorizer.config import CHROMA_PERSIST_DIR, EMBEDDING_MODEL
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from classifier import load_trained_model, predict_leaf_disease

debug = False

# --- OPTIMIZATION: Removed separate translate_gemini_json function ---
# The translation is now handled directly within the main generation prompt 
# to save a massive API call.

# --- NEW: ChromaDB Initialization (FIXED) ---
@st.cache_resource
def load_vector_db():
    """
    Connects to the local ChromaDB and loads the embedding model.
    """
    try:
        # 1. Load the Embedding Model 
        model_name = os.getenv("EMBEDDING_MODEL", "intfloat/e5-small-v2")
        embedding_model = SentenceTransformer(model_name)

        # 2. Define a wrapper for Chroma (used for encoding queries later)
        class STEmbeddingFunction:
            def __call__(self, input):
                # Handle both string and list inputs
                if isinstance(input, str):
                    input = [input]
                vectors = embedding_model.encode(input, normalize_embeddings=True)
                return vectors.tolist()

        # 3. Connect to Persistent Client
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store") 
        client = chromadb.PersistentClient(path=persist_dir)

        # 4. Get the Collection
        collection = client.get_collection(
            name="crop_disease_embeddings"
        )
        print("--- ChromaDB Collection Loaded Successfully ---")
        
        return collection, STEmbeddingFunction() 

    except Exception as e:
        st.error(f"Failed to load Vector DB: {e}. Please run the ingestion script to create the 'crop_disease_embeddings' collection.")
        return None, None 
# ------------------------------------

load_dotenv()


CHROMA_COLLECTION_NAME = "crop_disease_embeddings"

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chromadb_integration")


GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/e5-small-v2")
VECTOR_ID_PREFIX = os.getenv("VECTOR_ID_PREFIX", "cd")

genai.configure(api_key=GEMINI_API_KEY)

# Load DB and Embedding Function
chroma_collection, st_embedding_function = load_vector_db()

MODEL_PATH = "./my-crop-model-final"

# ------------------ BEGIN: label->json mapping (diseases only) ------------------

LABEL_MAP = {
    # Peppers
    "Bell_pepper leaf": "leaf_spot_blackpepper",
    "Bell_pepper leaf spot": "leaf_spot_blackpepper",
    "Pepper_bell_Bacterial_spot": "bacterial_spot_updated",
    "Pepperbell_healthy": "healthy",

    # Potato
    "Potato leaf early blight": "early_blight",
    "Potato leaf late blight": "late_blight",
    "Potato_Early_blight": "early_blight",
    "Potato_Late_blight": "late_blight",
    "Potato_healthy": "healthy",

    # Rice
    "Rice_Brown Spot": "brown_spot",
    "Rice_Leaf Blast": "leaf_blast",
    "Rice_Leaf scald": "leaf_scald",
    "Rice_Sheath Blight": "sheath_blight",
    "Rice_Bacterial Leaf Blight": None,

    # Wheat
    "Brown rust": "brown_rust",
    "Loose Smut": "loose_smut_with_crop",
    "Septoria": "septoria_leaf_blotch_with_crop",
    "Yellow rust": "yellow_rust_with_crop",

    # Tomato
    "Tomato Early blight leaf": "early_blight",
    "Tomato_Early_blight": "early_blight",
    "Tomato leaf late blight": "late_blight",
    "Tomato_Late_blight": "late_blight",
    "Tomato Septoria leaf spot": "septoria_leaf_spot",
    "Tomato_Septoria_leaf_spot": "septoria_leaf_spot",
    "Tomato leaf bacterial spot": "tomato_bacterial_spot",
    "Tomato_Bacterial_spot": "tomato_bacterial_spot",
    "Tomato mold leaf": "tomato_leaf_mold",
    "Tomato_Leaf_Mold": "tomato_leaf_mold",
    "Tomato leaf mosaic virus": "tomato_mosaic",
    "Tomato_Tomato_mosaic_virus": "tomato_mosaic",
    "Tomato leaf yellow virus": "tomato_leaf_curl",
    "TomatoTomato_YellowLeafCurl_Virus": "tomato_leaf_curl",
    "TomatoTarget_Spot": "tomato_target_spot",
    "Tomato_healthy": "healthy",
    "Tomato leaf": "tomato_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": None,

    # Generic
    "Yellow rust": "yellow_rust_with_crop",
    "Brown rust": "brown_rust",
    "Septoria": "septoria_leaf_spot",
    "Healthy": "healthy"
}

CROP_JSON_BASE = "./json_disease"

def _files_in_crop(crop_name: str):
    p = os.path.join(CROP_JSON_BASE, crop_name)
    if not os.path.isdir(p):
        return []
    return [os.path.join(p, f) for f in os.listdir(p) if f.endswith(".json")]

def get_matching_json_files_for_label(transformer_label: str, crop_hint: str = None, top_k: int = 3):
    """Return matching JSON files for detected label."""
    token = LABEL_MAP.get(transformer_label, None)
    if token is None:
        t = transformer_label.lower()
        t = re.sub(r"[^\w]+", "_", t)
        token = t.strip("_")
        if token in ("nitrogen_n", "phosphorus_p", "potassium_k", "n", "p", "k"):
            return []

    results = []
    if crop_hint:
        crop_dir = os.path.join(CROP_JSON_BASE, crop_hint)
        if os.path.isdir(crop_dir):
            for fname in os.listdir(crop_dir):
                if token in fname.lower() and fname.endswith(".json"):
                    results.append(os.path.join(crop_dir, fname))
    if not results:
        for crop in os.listdir(CROP_JSON_BASE):
            crop_dir = os.path.join(CROP_JSON_BASE, crop)
            if not os.path.isdir(crop_dir): continue
            for fname in os.listdir(crop_dir):
                if token in fname.lower() and fname.endswith(".json"):
                    results.append(os.path.join(crop_dir, fname))

    seen = set()
    out = []
    for r in results:
        if r not in seen:
            seen.add(r)
            out.append(r)
        if len(out) >= top_k:
            break
    return out

# ------------------ END: label->json mapping (diseases only) ------------------

# ==============================================================================
# FINAL TRANSLATIONS DICTIONARY (with Soil Types)
# ==============================================================================

TRANSLATIONS = {
    "en": {
        "page_title": "Smart Crop Detection",
        "main_header": "Smart Crop Detection",
        "sub_header": "Auto detect crop and leaf disease from a single photo",
        "upload_prompt": "Choose an image file...",
        "uploaded_caption": "Your Uploaded Leaf Image",
        "shc_prompt": "Upload your Soil Health Card PDF...",
        "shc_analysis_spinner": "Reading your Soil Health Card...",
        "shc_success": "Soil Health Card data extracted successfully!",
        "shc_error": "Soil data cannot be extracted. Please upload a valid PDF.",
        "detect_button": "Detect Disease",
        "analysis_spinner": "Analyzing your leaf...",
        "results_header": "Detection Results",
        "disease_detected": "Disease Detected:",
        "prevention_header": "Prevention & Care:",
        "chat_placeholder": "Ask about crops...",
        "language_prompt": "Select your language / अपनी भाषा चुनें",
        
        "generic": {
            "soil_type": "Soil Type",
            "nutrient_levels": "Nutrient Levels",
            "fertilizer_rec": "Fertilizer Recommendations",
            "location": "Location:",
            "upload_shc_prompt": "Upload a Soil Health Card (PDF) to see personalized soil insights here.",
            "upload_leaf_prompt": "Start by uploading a leaf image above.",
            "model_error": "Model not loaded",
            "model_error_desc": "Please check the application logs for errors.",
            "shc_details": "Soil Health Card Details",
            "advisories": "Advisories",
        },
        
        "nutrients": {
            "Nitrogen (N)": "Nitrogen (N)",
            "Phosphorus (P)": "Phosphorus (P)",
            "Potassium (K)": "Potassium (K)",
            "pH": "pH",
            "Organic Carbon (OC)": "Organic Carbon (OC)",
            "Sulphur (S)": "Sulphur (S)",
            "Zinc (Zn)": "Zinc (Zn)",
            "Boron (B)": "Boron (B)",
            "Iron (Fe)": "Iron (Fe)",
            "Manganese (Mn)": "Manganese (Mn)",
            "Copper (Cu)": "Copper (Cu)",
        },
        "status": {
            "Low": "Low",
            "High": "High",
            "OK": "OK",
            "range": "Range",
        },
        "fertilizers": {
            "conditioner": "Soil Conditioner: FYM / Compost / Manure",
            "combo1": "Fertilizer Combo 1:",
            "combo2": "Fertilizer Combo 2:",
            "dap": "DAP",
            "mop": "MOP",
            "urea": "Urea",
            "ssp": "SSP",
            "unit_kg_ha": "Kg/Ha",
            "unit_tonne_ha": "Tonne/Ha",
        },
        "model_outputs": {
            "Corn_leaf_blight": "Corn leaf blight",
            "Corn_leaf_blight_prevention": "Prevention steps for Corn leaf blight are not yet configured.",
            "default_prevention": "Prevention steps for {disease_name} are not yet configured."
        },
        "soil_types": {
            "Black": "Black",
            "Laterite": "Laterite"
            # Add more PDF soil types here
        }
    },
    
    # --- TELUGU TRANSLATIONS ---
    "te": {
        "page_title": "స్మార్ట్ పంట గుర్తింపు",
        "main_header": "స్మార్ట్ పంట గుర్తింపు",
        "sub_header": "ఒకే ఫోటో నుండి పంట మరియు ఆకు వ్యాధిని స్వయంచాలకంగా గుర్తించండి",
        "upload_prompt": "చిత్రం ఫైల్ ఎంచుకోండి...",
        "uploaded_caption": "మీ అప్లోడ్ చేసిన ఆకు చిత్రం",
        "shc_prompt": "మీ నేల ఆరోగ్య కార్డ్ PDF అప్లోడ్ చేయండి...",
        "shc_analysis_spinner": "మీ నేల ఆరోగ్య కార్డ్ చదువుతోంది...",
        "shc_success": "సాయిల్ హెల్త్ కార్డ్ డేటా విజయవంతంగా సంగ్రహించబడింది!",
        "shc_error": "మట్టి డేటాను సంగ్రహించడం సాధ్యం కాదు. దయచేసి చెల్లుబాటు అయ్యే PDFని అప్‌లోడ్ చేయండి.",
        "detect_button": "వ్యాధిని గుర్తించండి",
        "analysis_spinner": "మీ ఆకును విశ్లేషిస్తోంది...",
        "results_header": "గుర్తింపు ఫలితాలు",
        "disease_detected": "గుర్తించిన వ్యాధి:",
        "prevention_header": "నివారణ & సంరక్షణ:",
        "chat_placeholder": "పంటల గురించి అడగండి...",
        "language_prompt": "మీ భాషను ఎంచుకోండి / अपनी भाषा चुनें",

        "generic": {
            "soil_type": "నేల రకం",
            "nutrient_levels": "పోషక స్థాయిలు",
            "fertilizer_rec": "ఎరువుల సిఫార్సులు",
            "location": "స్థానం:",
            "upload_shc_prompt": "వ్యక్తిగతీకరించిన నేల అంతర్దృష్టులను ఇక్కడ చూడటానికి సాయిల్ హెల్త్ కార్డ్ (PDF)ని అప్‌లోడ్ చేయండి.",
            "upload_leaf_prompt": "పైన ఆకు చిత్రాన్ని అప్‌లోడ్ చేయడం ద్వారా ప్రారంభించండి.",
            "model_error": "మోడల్ లోడ్ కాలేదు",
            "model_error_desc": "దయచేసి లోపాల కోసం అప్లికేషన్ లాగ్‌లను తనిఖీ చేయండి.",
            "shc_details": "నేల ఆరోగ్య కార్డ్ వివరాలు",
            "advisories": "సలహాలు",
        },

        "nutrients": {
            "Nitrogen (N)": "నత్రజని (N)",
            "Phosphorus (P)": "భాస్వరం (P)",
            "Potassium (K)": "పొటాషియం (K)",
            "pH": "pH (ఆమ్ల క్షార సూచి)",
            "Organic Carbon (OC)": "సేంద్రీయ కార్బన్ (OC)",
            "Sulphur (S)": "గంధకం (S)",
            "Zinc (Zn)": "జింక్ (Zn)",
            "Boron (B)": "బోరాన్ (B)",
            "Iron (Fe)": "ఇనుము (Fe)",
            "Manganese (Mn)": "మాంగనీస్ (Mn)",
            "Copper (Cu)": "రాగి (Cu)",
        },
        "status": {
            "Low": "తక్కువ",
            "High": "అధిక",
            "OK": "సరి",
            "range": "పరిధి",
        },
        "fertilizers": {
            "conditioner": "నేల కండీషనర్: FYM / కంపోస్ట్ / ఎరువు",
            "combo1": "ఎరువుల కాంబో 1:",
            "combo2": "ఎరువుల కాంబో 2:",
            "dap": "DAP",
            "mop": "MOP",
            "urea": "యూరియా",
            "ssp": "SSP",
            "unit_kg_ha": "కేజీ/హెక్టారు",
            "unit_tonne_ha": "టన్ను/హెక్టారు",
        },
        "model_outputs": {
            "Corn_leaf_blight": "మొక్కజొన్న ఆకు ఎండు తెగులు",
            "Corn_leaf_blight_prevention": "మొక్కజొన్న ఆకు ఎండు తెగులు కోసం నివారణ చర్యలు ఇంకా కాన్ఫిగర్ చేయబడలేదు.",
            "default_prevention": "{disease_name} కోసం నివారణ చర్యలు ఇంకా కాన్ఫిగర్ చేయబడలేదు."
        },
        "soil_types": {
            "Black": "నల్లటి నేల",
            "Laterite": "లేటరైట్ నేల"
        }
    },
    
    # --- HINDI TRANSLATIONS ---
    "hi": {
        "page_title": "स्मार्ट फसल पहचान",
        "main_header": "स्मार्ट फसल पहचान",
        "sub_header": "एक फोटो से फसल और पत्ती की बीमारी का स्वतः पता लगाएं",
        "upload_prompt": "छवि फ़ाइल चुनें...",
        "uploaded_caption": "आपकी अपलोड की गई पत्ती छवि",
        "shc_prompt": "अपना मृदा स्वास्थ्य कार्ड PDF अपलोड करें...",
        "shc_analysis_spinner": "आपका मृदा स्वास्थ्य कार्ड पढ़ा जा रहा है...",
        "shc_success": "मृदा स्वास्थ्य कार्ड डेटा सफलतापूर्वक निकाला गया!",
        "shc_error": "मृदा डेटा निकाला नहीं जा सका। कृपया एक वैध PDF अपलोड करें।",
        "detect_button": "रोग का पता लगाएं",
        "analysis_spinner": "आपकी पत्ती का विश्लेषण किया जा रहा है...",
        "results_header": "पहचान के परिणाम",
        "disease_detected": "रोग का पता चला:",
        "prevention_header": "रोकथाम और देखभाल:",
        "chat_placeholder": "फसलों के बारे में पूछें...",
        "language_prompt": "अपनी भाषा चुनें / Select your language",
        
        "generic": {
            "soil_type": "मिट्टी का प्रकार",
            "nutrient_levels": "पोषक तत्व स्तर",
            "fertilizer_rec": "उर्वरक सिफारिशें",
            "location": "स्थान:",
            "upload_shc_prompt": "वैयक्तिकृत मिट्टी की जानकारी देखने के लिए मृदा स्वास्थ्य कार्ड (PDF) अपलोड करें।",
            "upload_leaf_prompt": "ऊपर पत्ती की छवि अपलोड करके प्रारंभ करें।",
            "model_error": "मॉडल लोड नहीं हुआ",
            "model_error_desc": "कृपया त्रुटियों के लिए एप्लिकेशन लॉग जांचें।",
            "shc_details": "मृदा स्वास्थ्य कार्ड विवरण",
            "advisories": "सलाह",
        },
        "nutrients": {
            "Nitrogen (N)": "नाइट्रोजन (N)",
            "Phosphorus (P)": "फास्फोरस (P)",
            "Potassium (K)": "पोटेशियम (K)",
            "pH": "पीएच (pH)",
            "Organic Carbon (OC)": "जैविक कार्बन (OC)",
            "Sulphur (S)": "सल्फर (S)",
            "Zinc (Zn)": "जिंक (Zn)",
            "Boron (B)": "बोरॉन (B)",
            "Iron (Fe)": "लोहा (Fe)",
            "Manganese (Mn)": "मैंगनीज (Mn)",
            "Copper (Cu)": "तांबा (Cu)",
        },
        "status": {
            "Low": "कम",
            "High": "उच्च",
            "OK": "ठीक",
            "range": "सीमा",
        },
        "fertilizers": {
            "conditioner": "मृदा कंडीशनर: FYM / खाद / खाद",
            "combo1": "उर्वरक कॉम्बो 1:",
            "combo2": "उर्वरक कॉम्बो 2:",
            "dap": "डीएपी",
            "mop": "एमओपी",
            "urea": "यूरिया",
            "ssp": "एसएसपी",
            "unit_kg_ha": "किग्रा/हेक्टेयर",
            "unit_tonne_ha": "टन/हेक्टेयर",
        },
        "model_outputs": {
            "Corn_leaf_blight": "मक्के की पत्ती का झुलसा रोग",
            "Corn_leaf_blight_prevention": "मक्के की पत्ती के झुलसा रोग के लिए रोकथाम के उपाय अभी तक कॉन्फ़िगर नहीं किए गए हैं।",
            "default_prevention": "{disease_name} के लिए रोकथाम के उपाय अभी तक कॉन्फ़िगर नहीं किए गए हैं."
        },
        "soil_types": {
            "Black": "काली मिट्टी",
            "Laterite": "लैटेराइट मिट्टी"
        }
    },
    
    # --- KANNADA TRANSLATIONS ---
    "kn": {
        "page_title": "ಸ್ಮಾರ್ಟ್ ಬೆಳೆ ಪತ್ತೆ",
        "main_header": "ಸ್ಮಾರ್ಟ್ ಬೆಳೆ ಪತ್ತೆ",
        "sub_header": "ಒಂದೇ ಫೋಟೋದಿಂದ ಬೆಳೆ ಮತ್ತು ಎಲೆ ರೋಗವನ್ನು ಸ್ವಯಂಚಾಲಿತವಾಗಿ ಪತ್ತೆ ಮಾಡಿ",
        "upload_prompt": "ಚಿತ್ರ ಫೈಲ್ ಆಯ್ಕೆಮಾಡಿ...",
        "uploaded_caption": "ನಿಮ್ಮ ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ಎಲೆ ಚಿತ್ರ",
        "shc_prompt": "ನಿಮ್ಮ ಮಣ್ಣಿನ ಆರೋಗ್ಯ ಕಾರ್ಡ್ PDF ಅನ್ನು ಅಪ್ಲೋಡ್ ಮಾಡಿ...",
        "shc_analysis_spinner": "ನಿಮ್ಮ ಮಣ್ಣಿನ ಆರೋಗ್ಯ ಕಾರ್ಡ್ ಓದಲಾಗುತ್ತಿದೆ...",
        "shc_success": "ಮಣ್ಣಿನ ಆರೋಗ್ಯ ಕಾರ್ಡ್ ಡೇಟಾವನ್ನು ಯಶಸ್ವಿಯಾಗಿ ಹೊರತೆಗೆಯಲಾಗಿದೆ!",
        "shc_error": "ಮಣ್ಣಿನ ಡೇಟಾವನ್ನು ಹೊರತೆಗೆಯಲು ಸಾಧ್ಯವಿಲ್ಲ. ದಯವಿಟ್ಟು ಮಾನ್ಯವಾದ PDF ಅನ್ನು ಅಪ್ಲೋಡ್ ಮಾಡಿ.",
        "detect_button": "ರೋಗವನ್ನು ಪತ್ತೆ ಮಾಡಿ",
        "analysis_spinner": "ನಿಮ್ಮ ಎಲೆಯನ್ನು ವಿಶ್ಲೇಷಿಸಲಾಗುತ್ತಿದೆ...",
        "results_header": "ಪತ್ತೆ ಫಲಿತಾಂಶಗಳು",
        "disease_detected": "ಪತ್ತೆಯಾದ ರೋಗ:",
        "prevention_header": "ತಡೆಗಟ್ಟುವಿಕೆ ಮತ್ತು ಆರೈಕೆ:",
        "chat_placeholder": "ಬೆಳೆಗಳ ಬಗ್ಗೆ ಕೇಳಿ...",
        "language_prompt": "ನಿಮ್ಮ ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ / अपनी भाषा चुनें",
        
        "generic": {
            "soil_type": "ಮಣ್ಣಿನ ವಿಧ",
            "nutrient_levels": "ಪೋಷಕಾಂಶಗಳ ಮಟ್ಟಗಳು",
            "fertilizer_rec": "ಗೊಬ್ಬರ ಶಿಫಾರಸುಗಳು",
            "location": "ಸ್ಥಳ:",
            "upload_shc_prompt": "ವೈಯಕ್ತಿಕಗೊಳಿಸಿದ ಮಣ್ಣಿನ ಒಳನೋಟಗಳನ್ನು ಇಲ್ಲಿ ನೋಡಲು ಮಣ್ಣಿನ ಆರೋಗ್ಯ ಕಾರ್ಡ್ (PDF) ಅನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ.",
            "upload_leaf_prompt": "ಮೇಲೆ ಎಲೆಯ ಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡುವ ಮೂಲಕ ಪ್ರಾರಂಭಿಸಿ.",
            "model_error": "ಮಾದರಿ ಲೋಡ್ ಆಗಿಲ್ಲ",
            "model_error_desc": "ದಯವಿಟ್ಟು ದೋಷಗಳಿಗಾಗಿ ಅಪ್ಲಿಕೇಶನ್ ಲಾಗ್‌ಗಳನ್ನು ಪರಿಶೀಲಿಸಿ.",
            "shc_details": "ಮಣ್ಣಿನ ಆರೋಗ್ಯ ಕಾರ್ಡ್ ವಿವರಗಳು",
            "advisories": "ಸಲಹೆಗಳು",
        },
        "nutrients": {
            "Nitrogen (N)": "ಸಾರಜನಕ (N)",
            "Phosphorus (P)": "ರಂಜಕ (P)",
            "Potassium (K)": "ಪೊಟ್ಯಾಸಿಯಮ್ (K)",
            "pH": "pH (ಪಿಎಚ್)",
            "Organic Carbon (OC)": "ಸಾವಯವ ಇಂಗಾಲ (OC)",
            "Sulphur (S)": "ಗಂಧಕ (S)",
            "Zinc (Zn)": "ಸತು (Zn)",
            "Boron (B)": "ಬೋರಾನ್ (B)",
            "Iron (Fe)": "ಕಬ್ಬಿಣ (Fe)",
            "Manganese (Mn)": "ಮ್ಯಾಂಗನೀಸ್ (Mn)",
            "Copper (Cu)": "ತಾಮ್ರ (Cu)",
        },
        "status": {
            "Low": "ಕಡಿಮೆ",
            "High": "ಹೆಚ್ಚು",
            "OK": "ಸರಿ",
            "range": "ವ್ಯಾಪ್ತಿ",
        },
        "fertilizers": {
            "conditioner": "ಮಣ್ಣಿನ ಕಂಡಿಷನರ್: FYM / ಕಂಪೋಸ್ಟ್ / ಗೊಬ್ಬರ",
            "combo1": "ಗೊಬ್ಬರ ಕಾಂಬೊ 1:",
            "combo2": "ಗೊಬ್ಬರ ಕಾಂಬೊ 2:",
            "dap": "ಡಿಎಪಿ",
            "mop": "ಎಂಒಪಿ",
            "urea": "ಯೂರಿಯಾ",
            "ssp": "ಎಸ್‌ಎಸ್‌ಪಿ",
            "unit_kg_ha": "ಕೆಜಿ/ಹೆ",
            "unit_tonne_ha": "ಟನ್/ಹೆ",
        },
        "model_outputs": {
            "Corn_leaf_blight": "ಮೆಕ್ಕೆಜೋಳದ ಎಲೆ ರೋಗ",
            "Corn_leaf_blight_prevention": "ಮೆಕ್ಕೆಜೋಳದ ಎಲೆ ರೋಗಕ್ಕೆ ತಡೆಗಟ್ಟುವ ಕ್ರಮಗಳನ್ನು ಇನ್ನೂ ಕಾನ್ಫಿಗರ್ ಮಾಡಲಾಗಿಲ್ಲ.",
            "default_prevention": "{disease_name} ಗೆ ತಡೆಗಟ್ಟುವ ಕ್ರಮಗಳನ್ನು ಇನ್ನೂ ಕಾನ್ಫಿಗರ್ ಮಾಡಲಾಗಿಲ್ಲ."
        },
        "soil_types": {
            "Black": "ಕಪ್ಪು ಮಣ್ಣು",
            "Laterite": "ಲ್ಯಾಟರೈಟ್ ಮಣ್ಣು"
        }
    },

    # --- TAMIL TRANSLATIONS ---
    "ta": {
        "page_title": "ஸ்மார்ட் பயிர் கண்டறிதல்",
        "main_header": "ஸ்மார்ட் பயிர் கண்டறிதல்",
        "sub_header": "ஒரே புகைப்படத்தில் இருந்து பயிர் மற்றும் இலை நோயை தானாக கண்டறியவும்",
        "upload_prompt": "படக் கோப்பைத் தேர்ந்தெடுக்கவும்...",
        "uploaded_caption": "நீங்கள் பதிவேற்றிய இலை படம்",
        "shc_prompt": "உங்கள் மண் சுகாதார அட்டை PDF ஐ பதிவேற்றவும்...",
        "shc_analysis_spinner": "உங்கள் மண் சுகாதார அட்டை படிக்கப்படுகிறது...",
        "shc_success": "மண் சுகாதார அட்டை தரவு வெற்றிகரமாக பிரித்தெடுக்கப்பட்டது!",
        "shc_error": "மண் தரவைப் பிரிக்க முடியவில்லை. சரியான PDF ஐ பதிவேற்றவும்.",
        "detect_button": "நோயைக் கண்டறியவும்",
        "analysis_spinner": "உங்கள் இலையை பகுப்பாய்வு செய்கிறது...",
        "results_header": "கண்டறிதல் முடிவுகள்",
        "disease_detected": "கண்டறியப்பட்ட நோய்:",
        "prevention_header": "தடுப்பு மற்றும் பராமரிப்பு:",
        "chat_placeholder": "பயிர்கள் பற்றி கேளுங்கள்...",
        "language_prompt": "உங்கள் மொழியை தேர்ந்தெடுங்கள் / अपनी भाषा चुनें",
        
        "generic": {
            "soil_type": "மண் வகை",
            "nutrient_levels": "ஊட்டச்சத்து அளவுகள்",
            "fertilizer_rec": "உரப் பரிந்துரைகள்",
            "location": "இடம்:",
            "upload_shc_prompt": "தனிப்பயனாக்கப்பட்ட மண் நுண்ணறிவுகளை இங்கே காண மண் சுகாதார அட்டையை (PDF) பதிவேற்றவும்.",
            "upload_leaf_prompt": "மேலே ஒரு இலைப் படத்தைப் பதிவேற்றுவதன் மூலம் தொடங்கவும்.",
            "model_error": "மாதிரி ஏற்றப்படவில்லை",
            "model_error_desc": "பிழைகளுக்கு பயன்பாட்டு பதிவுகளைச் சரிபார்க்கவும்.",
            "shc_details": "மண் சுகாதார அட்டை விவரங்கள்",
            "advisories": "ஆலோசனைகள்",
        },
        "nutrients": {
            "Nitrogen (N)": "நைட்ரஜன் (N)",
            "Phosphorus (P)": "பாஸ்பரஸ் (P)",
            "Potassium (K)": "பொட்டாசியம் (K)",
            "pH": "pH (கார அமில நிலை)",
            "Organic Carbon (OC)": "கரிம கார்பன் (OC)",
            "Sulphur (S)": "கந்தகம் (S)",
            "Zinc (Zn)": "துத்தநாகம் (Zn)",
            "Boron (B)": "போரான் (B)",
            "Iron (Fe)": "இரும்பு (Fe)",
            "Manganese (Mn)": "மாங்கனீசு (Mn)",
            "Copper (Cu)": "தாமிரம் (Cu)",
        },
        "status": {
            "Low": "குறைவு",
            "High": "அதிகம்",
            "OK": "சரி",
            "range": "வரம்பு",
        },
        "fertilizers": {
            "conditioner": "மண் கண்டிஷனர்: FYM / உரம் / எரு",
            "combo1": "உரம் காம்போ 1:",
            "combo2": "உரம் காம்போ 2:",
            "dap": "DAP",
            "mop": "MOP",
            "urea": "யூரியா",
            "ssp": "SSP",
            "unit_kg_ha": "கிலோ/ஹெக்டேர்",
            "unit_tonne_ha": "டன்/ஹெக்டேர்",
        },
        "model_outputs": {
            "Corn_leaf_blight": "சோள இலை கருகல் நோய்",
            "Corn_leaf_blight_prevention": "சோள இலை கருகல் நோய்க்கான தடுப்பு நடவடிக்கைகள் இன்னும் கட்டமைக்கப்படவில்லை.",
            "default_prevention": "{disease_name} க்கான தடுப்பு நடவடிக்கைகள் இன்னும் கட்டமைக்கப்படவில்லை."
        },
        "soil_types": {
            "Black": "கரிசல் மண்",
            "Laterite": "செம்மண்"
        }
    },

    # --- MALAYALAM TRANSLATIONS ---
    "ml": {
        "page_title": "സ്മാർട്ട് വിള കണ്ടെത്തൽ",
        "main_header": "സ്മാർട്ട് വിള കണ്ടെത്തൽ",
        "sub_header": "ഒരൊറ്റ ഫോട്ടോയിൽ നിന്ന് വിളയും ഇല രോഗവും സ്വയം കണ്ടെത്തുക",
        "upload_prompt": "ചിത്രം ഫയൽ തിരഞ്ഞെടുക്കുക...",
        "uploaded_caption": "നിങ്ങൾ അപ്‌ലോഡ് ചെയ്ത ഇലയുടെ ചിത്രം",
        "shc_prompt": "നിങ്ങളുടെ സോയിൽ ഹെൽത്ത് കാർഡ് PDF അപ്‌ലോഡ് ചെയ്യുക...",
        "shc_analysis_spinner": "നിങ്ങളുടെ സോയിൽ ഹെൽത്ത് കാർഡ് വായിക്കുന്നു...",
        "shc_success": "സോയിൽ ഹെൽത്ത് കാർഡ് ഡാറ്റ വിജയകരമായി എടുത്തു!",
        "shc_error": "മണ്ണിന്റെ ഡാറ്റ എക്സ്ട്രാക്റ്റുചെയ്യാൻ കഴിഞ്ഞില്ല. ദയവായി സാധുവായ ഒരു PDF അപ്‌ലോഡ് ചെയ്യുക.",
        "detect_button": "രോഗം കണ്ടെത്തുക",
        "analysis_spinner": "നിങ്ങളുടെ ഇല വിശകലനം ചെയ്യുന്നു...",
        "results_header": "കണ്ടെത്തൽ ഫലങ്ങൾ",
        "disease_detected": "കണ്ടെത്തിയ രോഗം:",
        "prevention_header": "പ്രതിരോധവും പരിചരണവും:",
        "chat_placeholder": "വിളകളെക്കുറിച്ച് ചോദിക്കുക...",
        "language_prompt": "നിങ്ങളുടെ ഭാഷ തിരഞ്ഞെടുക്കുക / अपनी भाषा चुनें",
        
        "generic": {
            "soil_type": " മണ്ണിന്റെ തരം",
            "nutrient_levels": "പോഷക നിലകൾ",
            "fertilizer_rec": "വളം ശുപാർശകൾ",
            "location": "സ്ഥലം:",
            "upload_shc_prompt": "വ്യക്തിഗതമാക്കിയ മണ്ണിന്റെ വിവരങ്ങൾ കാണുന്നതിന് സോയിൽ ഹെൽത്ത് കാർഡ് (PDF) അപ്‌ലോഡ് ചെയ്യുക.",
            "upload_leaf_prompt": "മുകളിൽ ഇലയുടെ ചിത്രം അപ്‌ലോഡ് ചെയ്തുകൊണ്ട് ആരംഭിക്കുക.",
            "model_error": "മോഡൽ ലോഡ് ചെയ്തില്ല",
            "model_error_desc": "പിശകുകൾക്കായി ദയവായി ആപ്ലിക്കേഷൻ ലോഗുകൾ പരിശോധിക്കുക.",
            "shc_details": "സോയിൽ ഹെൽത്ത് കാർഡ് വിശദാംശങ്ങൾ",
            "advisories": "ഉപദേശങ്ങൾ",
        },
        "nutrients": {
            "Nitrogen (N)": "നൈട്രജൻ (N)",
            "Phosphorus (P)": "ഫോസ്ഫറസ് (P)",
            "Potassium (K)": "പൊട്ടാസ്യം (K)",
            "pH": "pH (പിഎച്ച്)",
            "Organic Carbon (OC)": "ഓർഗാനിക് കാർബൺ (OC)",
            "Sulphur (S)": "സൾഫർ (S)",
            "Zinc (Zn)": "സിങ്ക് (Zn)",
            "Boron (B)": "ബോറോൺ (B)",
            "Iron (Fe)": "ഇരുമ്പ് (Fe)",
            "Manganese (Mn)": "മാംഗനീസ് (Mn)",
            "Copper (Cu)": "ചെമ്പ് (Cu)",
        },
        "status": {
            "Low": "കുറവ്",
            "High": "ഉയർന്നത്",
            "OK": "ശരി",
            "range": "പരിധി",
        },
        "fertilizers": {
            "conditioner": "മണ്ണ് കണ്ടീഷണർ: FYM / കമ്പോസ്റ്റ് / വളം",
            "combo1": "വളം കോംബോ 1:",
            "combo2": "വളം കോംബോ 2:",
            "dap": "ഡിഎപി",
            "mop": "എംഒപി",
            "urea": "യൂറിയ",
            "ssp": "എസ്എസ്പി",
            "unit_kg_ha": "കിഗ്രാം/ഹെക്ടർ",
            "unit_tonne_ha": "ടൺ/ഹെക്ടർ",
        },
        "model_outputs": {
            "Corn_leaf_blight": "ചോളത്തിന്റെ ഇല കരിച്ചിൽ",
            "Corn_leaf_blight_prevention": "ചോളത്തിന്റെ ഇല കരിച്ചിലിനുള്ള പ്രതിരോധ നടപടികൾ ഇതുവരെ കോൺഫിഗർ ചെയ്തിട്ടില്ല.",
            "default_prevention": "{disease_name} നുള്ള പ്രതിരോധ നടപടികൾ ഇതുവരെ കോൺഫിഗർ ചെയ്തിട്ടില്ല."
        },
        "soil_types": {
            "Black": "കറുത്ത മണ്ണ്",
            "Laterite": "ലാറ്ററൈറ്റ് മണ്ണ്"
        }
    },

    # --- GUJARATI TRANSLATIONS ---
    "gu": {
        "page_title": "સ્માર્ટ પાક શોધ",
        "main_header": "સ્માર્ટ પાક શોધ",
        "sub_header": "એક જ ફોટોમાંથી પાક અને પાન રોગની આપમેળે શોધ કરો",
        "upload_prompt": "છબી ફાઇલ પસંદ કરો...",
        "uploaded_caption": "તમારી અપલોડ કરેલી પર્ણ છબી",
        "shc_prompt": "તમારું સોઇલ હેલ્થ કાર્ડ PDF અપલોડ કરો...",
        "shc_analysis_spinner": "તમારું સોઇલ હેલ્થ કાર્ડ વાંચી રહ્યું છે...",
        "shc_success": "સોઇલ હેલ્થ કાર્ડ ડેટા સફળતાપૂર્વક કાઢવામાં આવ્યો!",
        "shc_error": "માટીનો ડેટા કાઢી શકાતો નથી. કૃપા કરીને માન્ય PDF અપલોડ કરો.",
        "detect_button": "રોગ શોધો",
        "analysis_spinner": "તમારા પર્ણનું વિશ્લેષણ કરી રહ્યું છે...",
        "results_header": "શોધ પરિણામો",
        "disease_detected": "શોધાયેલ રોગ:",
        "prevention_header": "નિવારણ અને સંભાળ:",
        "chat_placeholder": "પાક વિશે પૂછો...",
        "language_prompt": "તમારી ભાષા પસંદ કરો / अपनी भाषा चुनें",
        
        "generic": {
            "soil_type": "માટીનો પ્રકાર",
            "nutrient_levels": "પોષકતત્ત્વોનું સ્તર",
            "fertilizer_rec": "ખાતરની ભલામણો",
            "location": "સ્થાન:",
            "upload_shc_prompt": "વ્યક્તિગત માટીની આંતરદૃષ્ટિ જોવા માટે સોઇલ હેલ્થ કાર્ડ (PDF) અપલોડ કરો.",
            "upload_leaf_prompt": "ઉપર પર્ણની છબી અપલોડ કરીને પ્રારંભ કરો.",
            "model_error": "મોડેલ લોડ થયું નથી",
            "model_error_desc": "કૃપા કરીને ભૂલો માટે એપ્લિકેશન લોગ્સ તપાસો.",
            "shc_details": "સોઇલ હેલ્થ કાર્ડની વિગતો",
            "advisories": "સલાહ",
        },
        "nutrients": {
            "Nitrogen (N)": "નાઇટ્રોજન (N)",
            "Phosphorus (P)": "ફોસ્ફરસ (P)",
            "Potassium (K)": "પોટેશિયમ (K)",
            "pH": "pH (પીએચ)",
            "Organic Carbon (OC)": "ઓર્ગેનિક કાર્બન (OC)",
            "Sulphur (S)": "સલ્ફર (S)",
            "Zinc (Zn)": "ઝીંક (Zn)",
            "Boron (B)": "બોરોન (B)",
            "Iron (Fe)": "આયર્ન (Fe)",
            "Manganese (Mn)": "મેંગેનીઝ (Mn)",
            "Copper (Cu)": "કોપર (Cu)",
        },
        "status": {
            "Low": "ઓછું",
            "High": "ઉચ્ચ",
            "OK": "બરાબર",
            "range": "શ્રેણી",
        },
        "fertilizers": {
            "conditioner": "સોઇલ કન્ડિશનર: FYM / કમ્પોસ્ટ / ખાતર",
            "combo1": "ખાતર કોમ્બો 1:",
            "combo2": "ખાતર કોમ્બો 2:",
            "dap": "ડીએપી",
            "mop": "એમઓપી",
            "urea": "યુરિયા",
            "ssp": "એસએસપી",
            "unit_kg_ha": "કિગ્રા/હેક્ટર",
            "unit_tonne_ha": "ટન/હેક્ટર",
        },
        "model_outputs": {
            "Corn_leaf_blight": "મકાઈનો પર્ણ ઝાળ",
            "Corn_leaf_blight_prevention": "મકાઈના પર્ણ ઝાળ માટે નિવારણ પગલાં હજુ સુધી ગોઠવેલ નથી.",
            "default_prevention": "{disease_name} માટે નિવારણ પગલાં હજુ સુધી ગોઠવેલ નથી."
        },
        "soil_types": {
            "Black": "કાળી માટી",
            "Laterite": "લેટેરાઇટ માટી"
        }
    },

    # --- BENGALI TRANSLATIONS ---
    "bn": {
        "page_title": "স্মার্ট ফসল সনাক্তকরণ",
        "main_header": "স্মার্ট ফসল সনাক্তকরণ",
        "sub_header": "একটি ফটো থেকে ফসল এবং পাতার রোগ স্বয়ংক্রিয়ভাবে সনাক্ত করুন",
        "upload_prompt": "ছবির ফাইল নির্বাচন করুন...",
        "uploaded_caption": "আপনার আপলোড করা পাতার ছবি",
        "shc_prompt": "আপনার সয়েল হেলথ কার্ড PDF আপলোড করুন...",
        "shc_analysis_spinner": "আপনার সয়েল হেলথ কার্ড পড়া হচ্ছে...",
        "shc_success": "সয়েল হেলথ কার্ডের ডেটা সফলভাবে বের করা হয়েছে!",
        "shc_error": "মাটির ডেটা বের করা যাচ্ছে না। অনুগ্রহ করে একটি বৈধ PDF আপলোড করুন।",
        "detect_button": "রোগ সনাক্ত করুন",
        "analysis_spinner": "আপনার পাতা বিশ্লেষণ করা হচ্ছে...",
        "results_header": "শনাক্তকরণ ফলাফল",
        "disease_detected": "শনাক্ত করা রোগ:",
        "prevention_header": "প্রতিরোধ ও যত্ন:",
        "chat_placeholder": "ফসল সম্পর্কে জিজ্ঞাসা করুন...",
        "language_prompt": "আপনার ভাষা নির্বাচন করুন / अपनी भाषा चुनें",
        
        "generic": {
            "soil_type": "মাটির ধরন",
            "nutrient_levels": "পুষ্টি স্তর",
            "fertilizer_rec": "সার সুপারিশ",
            "location": "অবস্থান:",
            "upload_shc_prompt": "ব্যক্তিগতকৃত মাটির অন্তর্দৃষ্টি দেখতে সয়েল হেলথ কার্ড (PDF) আপলোড করুন।",
            "upload_leaf_prompt": "উপরে একটি পাতার ছবি আপলোড করে শুরু করুন।",
            "model_error": "মডেল লোড করা হয়নি",
            "model_error_desc": "ত্রুটির জন্য অনুগ্রহ করে অ্যাপ্লিকেশন লগ চেক করুন।",
            "shc_details": "সয়েল হেলথ কার্ডের বিবরণ",
            "advisories": "উপদেশ",
        },
        "nutrients": {
            "Nitrogen (N)": "নাইট্রোজেন (N)",
            "Phosphorus (P)": "ফসফরাস (P)",
            "Potassium (K)": "পটাসিয়াম (K)",
            "pH": "pH (পিএইচ)",
            "Organic Carbon (OC)": "জৈব কার্বন (OC)",
            "Sulphur (S)": "সালফার (S)",
            "Zinc (Zn)": "জিঙ্ক (Zn)",
            "Boron (B)": "বোরন (B)",
            "Iron (Fe)": "আয়রন (Fe)",
            "Manganese (Mn)": "ম্যাঙ্গানিজ (Mn)",
            "Copper (Cu)": "কপার (Cu)",
        },
        "status": {
            "Low": "কম",
            "High": "উচ্চ",
            "OK": "ঠিক আছে",
            "range": "পরিসর",
        },
        "fertilizers": {
            "conditioner": "সয়েল কন্ডিশনার: FYM / কম্পোস্ট / সার",
            "combo1": "সার কম্বো ১:",
            "combo2": "সার কম্বো ২:",
            "dap": "ডিএপি",
            "mop": "এমওপি",
            "urea": "ইউরিয়া",
            "ssp": "এসএসপি",
            "unit_kg_ha": "কেজি/হেক্টর",
            "unit_tonne_ha": "টন/হেক্টর",
        },
        "model_outputs": {
            "Corn_leaf_blight": "ভুট্টার পাতার ব্লাইট",
            "Corn_leaf_blight_prevention": "ভুট্টার পাতার ব্লাইটের জন্য প্রতিরোধের পদক্ষেপগুলি এখনও কনফিগার করা হয়নি।",
            "default_prevention": "{disease_name} এর জন্য প্রতিরোধের পদক্ষেপগুলি এখনও কনফিগার করা হয়নি।"
        },
        "soil_types": {
            "Black": "কালো মাটি",
            "Laterite": "ল্যাটেরাইট মাটি"
        }
    },

    # --- PUNJABI TRANSLATIONS ---
    "pa": {
        "page_title": "ਸਮਾਰਟ ਫਸਲ ਖੋਜ",
        "main_header": "ਸਮਾਰਟ ਫਸਲ ਖੋਜ",
        "sub_header": "ਇੱਕ ਫੋਟੋ ਤੋਂ ਫਸਲ ਅਤੇ ਪੱਤੇ ਦੀ ਬੀਮਾਰੀ ਆਪਣੇ ਆਪ ਖੋਜੋ",
        "upload_prompt": "ਚਿੱਤਰ ਫਾਈਲ ਚੁਣੋ...",
        "uploaded_caption": "ਤੁਹਾਡੀ ਅੱਪਲੋਡ ਕੀਤੀ ਪੱਤੇ ਦੀ ਤਸਵੀਰ",
        "shc_prompt": "ਆਪਣਾ ਸੋਇਲ ਹੈਲਥ ਕਾਰਡ PDF ਅੱਪਲੋਡ ਕਰੋ...",
        "shc_analysis_spinner": "ਤੁਹਾਡਾ ਸੋਇਲ ਹੈਲਥ ਕਾਰਡ ਪੜ੍ਹਿਆ ਜਾ ਰਿਹਾ ਹੈ...",
        "shc_success": "ਸੋਇਲ ਹੈਲਥ ਕਾਰਡ ਡੇਟਾ ਸਫਲਤਾਪੂਰਵਕ ਕੱਢਿਆ ਗਿਆ!",
        "shc_error": "ਮਿੱਟੀ ਦਾ ਡੇਟਾ ਨਹੀਂ ਕੱਢਿਆ ਜਾ ਸਕਦਾ। ਕਿਰਪਾ ਕਰਕੇ ਇੱਕ ਵੈਧ PDF ਅੱਪਲᴏਡ ਕਰੋ।",
        "detect_button": "ਬੀਮਾਰੀ ਖੋਜੋ",
        "analysis_spinner": "ਤੁਹਾਡੇ ਪੱਤੇ ਦਾ ਵਿਸ਼ਲੇਸ਼ਣ ਕੀਤਾ ਜਾ ਰਿਹਾ ਹੈ...",
        "results_header": "ਖੋਜ ਨਤੀਜੇ",
        "disease_detected": "ਖੋਜੀ ਗਈ ਬਿਮਾਰੀ:",
        "prevention_header": "ਰੋਕਥਾਮ ਅਤੇ ਦੇਖਭਾਲ:",
        "chat_placeholder": "ਫਸਲਾਂ ਬਾਰੇ ਪੁੱਛੋ...",
        "language_prompt": "ਆਪਣੀ ਭਾਸ਼ਾ ਚੁਣੋ / अपनी भाषा चुनें",
        
        "generic": {
            "soil_type": "ਮਿੱਟੀ ਦੀ ਕਿਸਮ",
            "nutrient_levels": "ਪੌਸ਼ਟਿਕ ਤੱਤ ਦਾ ਪੱਧਰ",
            "fertilizer_rec": "ਖਾਦ ਦੀਆਂ ਸਿਫਾਰਸ਼ਾਂ",
            "location": "ਸਥਾਨ:",
            "upload_shc_prompt": "ਵਿਅਕਤੀਗਤ ਮਿੱਟੀ ਦੀ ਜਾਣਕਾਰੀ ਦੇਖਣ ਲਈ ਸੋਇਲ ਹੈਲਥ ਕਾਰਡ (PDF) ਅੱਪਲੋਡ ਕਰੋ।",
            "upload_leaf_prompt": "ਉੱਪਰ ਪੱਤੇ ਦੀ ਤਸਵੀਰ ਅੱਪਲੋਡ ਕਰਕੇ ਸ਼ੁਰੂ ਕਰੋ।",
            "model_error": "ਮਾਡਲ ਲੋਡ ਨਹੀਂ ਹੋਇਆ",
            "model_error_desc": "ਕਿਰਪਾ ਕਰਕੇ ਗਲਤੀਆਂ ਲਈ ਐਪਲੀਕੇਸ਼ਨ ਲੌਗਸ ਦੀ ਜਾਂਚ ਕਰੋ।",
            "shc_details": "ਸੋਇਲ ਹੈਲਥ ਕਾਰਡ ਦੇ ਵੇਰਵੇ",
            "advisories": "ਸਲਾਹਾਂ",
        },
        "nutrients": {
            "Nitrogen (N)": "ਨਾਈਟ੍ਰੋਜਨ (N)",
            "Phosphorus (P)": "ਫਾਸਫੋਰਸ (P)",
            "Potassium (K)": "ਪੋਟਾਸ਼ੀਅਮ (K)",
            "pH": "pH (ਪੀਐਚ)",
            "Organic Carbon (OC)": "ਜੈਵਿਕ ਕਾਰਬਨ (OC)",
            "Sulphur (S)": "ਸਲਫਰ (S)",
            "Zinc (Zn)": "ਜ਼ਿੰਕ (Zn)",
            "Boron (B)": "ਬੋਰੋਨ (B)",
            "Iron (Fe)": "ਆਇਰਨ (Fe)",
            "Manganese (Mn)": "ਮੈਂਗਨੀਜ਼ (Mn)",
            "Copper (Cu)": "ਕਾਂਪਰ (Cu)",
        },
        "status": {
            "Low": "ਘੱਟ",
            "High": "ਉੱਚ",
            "OK": "ਠੀਕ ਹੈ",
            "range": "ਰੇਂਜ",
        },
        "fertilizers": {
            "conditioner": "ਮਿੱਟੀ ਕੰਡੀਸ਼ਨਰ: FYM / ਕੰਪੋਸਟ / ਰੂੜੀ",
            "combo1": "ਖਾਦ ਕੰਬੋ 1:",
            "combo2": "ਖਾਦ ਕੰਬੋ 2:",
            "dap": "ਡੀਏਪੀ",
            "mop": "ਐਮਓਪੀ",
            "urea": "ਯੂਰੀਆ",
            "ssp": "ਐਸਐਸਪੀ",
            "unit_kg_ha": "ਕਿਲੋ/ਹੈਕਟੇਅਰ",
            "unit_tonne_ha": "ਟਨ/ਹੈਕਟੇਅਰ",
        },
        "model_outputs": {
            "Corn_leaf_blight": "ਮੱਕੀ ਦੇ ਪੱਤਿਆਂ ਦਾ ਝੁਲਸ ਰੋਗ",
            "Corn_leaf_blight_prevention": "ਮੱਕੀ ਦੇ ਪੱਤਿਆਂ ਦੇ ਝੁਲਸ ਰੋਗ ਲਈ ਰੋਕਥਾਮ ਦੇ ਕਦਮ ਅਜੇ ਤੱਕ ਕੌਂਫਿਗਰ ਨਹੀਂ ਕੀਤੇ ਗਏ ਹਨ।",
            "default_prevention": "{disease_name} ਲਈ ਰੋਕਥਾਮ ਦੇ ਕਦਮ ਅਜੇ ਤੱਕ ਕੌਂਫਿਗਰ ਨਹੀਂ ਕੀਤੇ ਗਏ ਹਨ।"
        },
        "soil_types": {
            "Black": "ਕਾਲੀ ਮਿੱਟੀ",
            "Laterite": "ਲੈਟਰਾਈਟ ਮਿੱਟੀ"
        }
    },
}

LANGUAGE_NAMES = {
    "en": "English",
    "te": "తెలుగు (Telugu)",
    "hi": "हिंदी (Hindi)",
    "kn": "ಕನ್ನಡ (Kannada)",
    "ta": "தமிழ் (Tamil)",
    "ml": "മലയാളം (Malayalam)",
    "gu": "ગુજરાતી (Gujarati)",
    "bn": "বাংলা (Bengali)",
    "pa": "ਪੰਜਾਬੀ (Punjabi)",
}

def inject_custom_css():
    st.markdown("""
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        .stApp {
            background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        }
        
        .main {
            padding: 2rem;
        }
        
        .header-title {
            text-align: center;
            background: linear-gradient(120deg, #66bb6a 0%, #81c784 100%);
            border-radius: 15px;
            padding: 30px 20px;
            color: white;
            font-size: 2.8em;
            font-weight: 900;
            margin-bottom: 1rem;
            text-shadow: 2px 2px 6px rgba(0,0,0,0.2);
            box-shadow: 0 8px 20px rgba(0,0,0,0.15);
        }
        
        .sub-header {
            text-align: center;
            color: #1b5e20;
            font-size: 1.2em;
            font-weight: 500;
            margin-bottom: 2rem;
            letter-spacing: 0.5px;
        }
        
        .card {
            background: linear-gradient(135deg, #ffffff 0%, #f1f8e9 100%);
            border: 2px solid #c8e6c9;
            border-radius: 15px;
            padding: 2rem;
            margin: 1.5rem 0;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            transition: all 0.3s ease;
        }
        
        .section-header {
            color: #2e7d32;
            font-size: 1.5rem;
            font-weight: 700;
            margin: 1.5rem 0 1rem 0;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .result-success {
            background: linear-gradient(135deg, #c8e6c9 0%, #a5d6a7 100%);
            border-left: 5px solid #43a047;
            padding: 1.5rem;
            border-radius: 10px;
            color: #000000;
            font-weight: 700;
            margin: 1rem 0;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        
        .result-info {
            background: linear-gradient(135deg, #bbdefb 0%, #90caf9 100%);
            border-left: 5px solid #1976d2;
            padding: 1.5rem;
            border-radius: 10px;
            color: #000000;
            font-weight: 700;
            margin: 1rem 0;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }
        
        .nutrient-levels-box {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            border-left: 5px solid #43a047;
            padding: 1.5rem;
            border-radius: 10px;
            margin: 1rem 0;
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        }
        
        .nutrient-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.8rem 0;
            border-bottom: 1px solid #d0d0d0;
            color: #ffffff;
            font-weight: 600;
            font-size: 0.95rem;
        }
        
        .nutrient-item {
            background: linear-gradient(135deg, #fff9c4 0%, #fff59d 100%);
            border-radius: 8px;
            padding: 0.8rem 1.2rem;
            margin: 0.5rem 0;
            border-left: 4px solid #fbc02d;
            color: #000000;
            font-weight: 600;
            transition: all 0.3s ease;
            display: inline-block;
            margin-right: 0.8rem;
        }
        
        .divider {
            height: 2px;
            background: linear-gradient(90deg, transparent, #43a047, transparent);
            margin: 2rem 0;
            border-radius: 2px;
        }
        
        .stButton > button {
            background: linear-gradient(45deg, #43a047 0%, #66bb6a 100%) !important;
            color: white !important;
            font-weight: bold !important;
            font-size: 1rem !important;
            padding: 12px 28px !important;
            border-radius: 25px !important;
            border: none !important;
            transition: all 0.3s ease !important;
            box-shadow: 0 4px 12px rgba(67, 160, 71, 0.4) !important;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 6px 16px rgba(67, 160, 71, 0.6) !important;
            background: linear-gradient(45deg, #388e3c 0%, #43a047 100%) !important;
        }

        /* NEW STYLE FOR CROP BOXES */
        .crop-box {
            background: linear-gradient(135deg, #ffffff 0%, #e8f5e9 100%);
            border: 2px solid #81c784;
            border-radius: 12px;
            padding: 15px 5px;
            text-align: center;
            font-weight: 800;
            color: #1b5e20;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            transition: transform 0.2s;
            margin-bottom: 10px;
        }
        
        .crop-box:hover {
            transform: translateY(-5px);
            box-shadow: 0 6px 12px rgba(0,0,0,0.15);
            background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        }

        /* NEW CSS for leaf image container */
        .leaf-image-container {
            max-width: 300px; /* Reduced size as requested */
            margin: 1rem auto;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        }
        .leaf-image-container img {
            width: 100%;
            height: auto;
            display: block;
        }
    </style>
    """, unsafe_allow_html=True)

# @st.cache_resource
# def load_model():
#     """Loads the model and processor from the specified path."""
#     try:
#         processor = AutoImageProcessor.from_pretrained(MODEL_PATH)
#         model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)
#         return processor, model
#     except Exception as e:
#         st.error(f"Error loading the model: {e}. Please check the model path: '{MODEL_PATH}'", icon="⚠️")
#         return None, None

def detect_disease(image, model, processor, T):
    """Performs disease detection on the given image."""
    if model is None or processor is None:
        return T["generic"]["model_error"], [T["generic"]["model_error_desc"]]
        
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        
    logits = outputs.logits
    predicted_class_idx = logits.argmax(-1).item()
    
    disease_key = model.config.id2label[predicted_class_idx]
    translated_disease_name = T["model_outputs"].get(disease_key, disease_key)
    
    prevention_key = disease_key + "_prevention"
    translated_prevention = T["model_outputs"].get(prevention_key, 
        T["model_outputs"]["default_prevention"].format(disease_name=translated_disease_name)
    )

    return translated_disease_name, [translated_prevention]

# -------------------- MOCK DETECTOR & DEMO STREAM_RAG LOADER --------------------
USE_MOCK_DETECTOR = True

def detect_disease_mock(image=None, debug=False):
    """Return a list of (label, confidence) tuples."""
    return [("Tomato_Early_blight", 0.92)]

def normalize_label_for_token(label: str):
    """Return a compact token used by LABEL_MAP mapping / filenames."""
    return label.strip()

def load_demo_stream_rag(detected_labels_conf, crop_hint="tomato"):
    """Build the 'stream_rag' structure."""
    stream_rag = {
        "request_id": "demo",
        "timestamp": None,
        "ml_results": [],
        "shc": {"crop": crop_hint},
        "weather": {},
        "risk_assessments": [],
        "recommendations": []
    }
    
    for lbl, conf in detected_labels_conf:
        files = get_matching_json_files_for_label(lbl, crop_hint=crop_hint, top_k=3)
        stream_rag["ml_results"].append({
            "raw_label": lbl,
            "disease_key": normalize_label_for_token(lbl),
            "confidence": conf
        })
        
        for p in files:
            try:
                with open(p, "r", encoding="utf-8") as f:
                    full = json.load(f)
                rec = {
                    "disease_name": full.get("disease_name", lbl),
                    "source_path": p,
                    "metadata": {"file_name": os.path.basename(p)},
                    "full_json": full
                }
                stream_rag["recommendations"].append(rec)
            except Exception as e:
                if debug:
                    print("Demo loader can't open", p, e)
                continue
        
        stream_rag["risk_assessments"].append({
            "disease_key": normalize_label_for_token(lbl),
            "risk_score": 0.75,
            "action_tier": "PRECAUTION"
        })
    
    st.session_state["stream_rag"] = stream_rag
    return stream_rag


# ------------------ BEGIN: Gemini wrapper (FIXED) ------------------
def call_gemini_structured(question: str, context: dict, target_lang: str = "en") -> dict:
    """
    Calls Gemini to convert merged context into a structured recommendation JSON.
    Returns a dict like: {"do_now": [...], "precautions": [...], "why": "...", "sources": [...]}
    
    OPTIMIZED: Includes translation instruction in the prompt to avoid a second API call.
    """
    system_prompt = (
    "You are an expert agricultural advisor.\n"
    "You will receive two sources of information:\n"
    "1. DETECTED_DISEASE_DATA (Primary Source) → This contains ICAR-approved cure data.\n"
    "   - This includes chemical names, dosages, timings, and methods.\n"
    "   - These values are ALWAYS correct and MUST NOT be changed or overwritten.\n"
    "   - If any dosage or application detail exists in this data, you MUST use it exactly.\n"
    "\n"
    "2. RELATED_KNOWLEDGE_BASE (Vector DB) → This contains additional agronomic context.\n"
    "   - Use this ONLY for reasoning, explanations, comparisons, symptoms, and prevention.\n"
    "   - NEVER use Vector DB documents to change numerical values.\n"
    "   - NEVER override dosage, interval, or chemical names provided in Primary Source.\n"
    "   - The Vector DB documents are in English. Translate concepts accurately.\n"
    "\n"
    "Your job is to merge BOTH sources into a structured JSON containing:\n"
    "- do_now: List of immediate farmer-friendly actions.\n"
    "- do_now_detailed: Object containing detailed actions broken into:\n"
    "    * chemical_control (MUST be a list of objects with keys: name, dosage, timing, method)\n"
    "    * biological_control (1–3 concise actionable steps)\n"
    "    * cultural_management (1–3 concise actionable steps)\n"
    "- precautions: List of safety and handling precautions.\n"
    "- why: Explanation combining reasoning from both JSON and Vector DB.\n"
    "- sources: List of {name, published} showing where insights came from.\n"
    "\n"
    f"IMPORTANT: Translate ALL text values in the JSON output to {target_lang} language.\n"
    "Keep keys in English. Only translate the values.\n"
    "\n"
    "CRITICAL RULES:\n"
    "- NEVER hallucinate chemical information.\n"
    "- NEVER invent dosages or timings.\n"
    "- ALWAYS prioritize Primary Source (JSON) over Vector DB when conflicts exist.\n"
    "- ONLY use Vector DB to expand context, NOT to alter core treatment instructions.\n"
)

    
    
   # --- FIX: Combine Specifics (Local) with Context (Vector DB) ---
    
    # 1. Get the FULL content of the specific detected disease (Guarantees Chemical/Dosage info is present)
    json_context = json.dumps(context.get('session_recommendations', []))
    
    # 2. Get the retrieved chunks from ChromaDB (Adds extra context or info on other similar diseases)
    chroma_context = json.dumps(context.get('retrieved_documents', []))

    # 3. Send BOTH to the LLM
    # We label them clearly so the LLM knows which is the specific "Current Case" data
    payload_text = (
        f"DETECTED_DISEASE_DATA (Primary Source):\n{json_context}\n\n"
        f"RELATED_KNOWLEDGE_BASE (Vector DB):\n{chroma_context}\n\n"
        f"USER_QUESTION:\n{question}"
    )

    try:
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            return {"error": "GEMINI_API_KEY missing", "do_now": [], "precautions": [], "sources": []}
        
        # 1. Configure the model
        model = genai.GenerativeModel("gemini-2.5-flash")
        
        # 2. Define strict JSON generation config
        generation_config = genai.types.GenerationConfig(
            response_mime_type="application/json"
        )
        
        # 3. Adjust safety settings to allow pesticide/chemical discussions
        safety_settings = [
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
        ]

        full_prompt = f"{system_prompt}\n\n{payload_text}"
        
        # 4. Generate content with config
        response = model.generate_content(
            full_prompt,
            generation_config=generation_config,
            safety_settings=safety_settings
        )
        
        text_out = response.text if hasattr(response, 'text') else str(response)
        
        # 5. parsing (simplified because JSON mode is on)
        try:
            # Clean potential markdown just in case
            text_out = re.sub(r'```json\s*', '', text_out)
            text_out = re.sub(r'```\s*', '', text_out)
            return json.loads(text_out)
        except json.JSONDecodeError:
            return {"why": "Error parsing JSON response", "do_now": [], "precautions": []}

    except Exception as e:
        print(f"Gemini API Error: {str(e)}")
        return {
            "error": str(e),
            "do_now": ["Could not generate advice due to error."],
            "precautions": [],
            "why": str(e),
            "sources": []
        }
# ------------------ END: Gemini wrapper ------------------

def extract_detailed_shc_data(pdf_file, T):
    """Extracts soil nutrient data from a Soil Health Card PDF."""
    try:
        doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
        full_text = ""
        for page in doc:
            full_text += page.get_text()
        
        flat_text = full_text.replace("\n", " ")
        
        data = {
            "location": None,
            "nutrients": [],
            "soil_type": None,
            "recommendations": None
        }
        
        location = re.search(r"Address\s*:\s*(.*?)(?:Test ID|Testing Date)", flat_text)
        if location:
            data["location"] = location.group(1).strip()
        
        nutrient_patterns = {
            "Nitrogen (N)": (r"AVAILABLE NITROGEN\s*\(N\)\s*([\d.]+)\s*kg/ha", (280, 560)),
            "Phosphorus (P)": (r"AVAILABLE PHOSPHORUS\s*\(P\)\s*([\d.]+)\s*kg/ha", (10, 25)),
            "Potassium (K)": (r"AVAILABLE POTASSIUM\s*\(K\)\s*([\d.]+)\s*kg/ha", (120, 280)),
            "pH": (r"PH\s*\(pH\)\s*([\d.]+)", (5.5, 8.5)),
            "Organic Carbon (OC)": (r"ORGANIC CARBON\s*\(OC\)\s*([\d.]+)\s*w%", (0.50, 0.75)),
            "Sulphur (S)": (r"AVAILABLE SULPHUR\s*\(S\)\s*([\d.]+)\s*ppm", (10, float("inf"))),
            "Zinc (Zn)": (r"AVAILABLE ZINC\s*\(Zn\)\s*([\d.]+)\s*ppm", (0.65, float("inf"))),
            "Boron (B)": (r"AVAILABLE BORON\s*\(B\)\s*([\d.]+)\s*ppm", (0.52, float("inf"))),
            "Iron (Fe)": (r"AVAILABLE IRON\s*\(Fe\)\s*([\d.]+)\s*ppm", (4, float("inf"))),
            "Manganese (Mn)": (r"AVAILABLE MANGANESE\s*\(Mn\)\s*([\d.]+)\s*ppm", (2, float("inf"))),
            "Copper (Cu)": (r"AVAILABLE COPPER\s*\(Cu\)\s*([\d.]+)\s*ppm", (0.2, float("inf"))),
        }
        
        for nutrient_key, (pattern, (low, high)) in nutrient_patterns.items():
            match = re.search(pattern, flat_text, re.IGNORECASE)
            if match:
                value = float(match.group(1))
                status_key = "OK"
                if value < low: 
                    status_key = "Low"
                elif value > high: 
                    status_key = "High"
                
                translated_name = T["nutrients"].get(nutrient_key, nutrient_key)
                translated_status = T["status"].get(status_key, status_key)

                data["nutrients"].append({
                    "name": translated_name,
                    "value": value,
                    "status": translated_status,
                    "status_key": status_key,
                    "range": f"{low}-{high}" if high != float("inf") else f"{low}-inf"
                })
        
        soil_type_match = re.search(r"Soil Type\s*:\s*(.*?)\s", flat_text)
        if soil_type_match:
            soil_type_key = soil_type_match.group(1).strip()
            translated_soil_type = T["soil_types"].get(soil_type_key, soil_type_key)
            data["soil_type"] = translated_soil_type
        
        rec_match = re.search(
            r"FYM\s*/\s*Compost\s*/\s*Manure.*?-\s*(\d+\.\d+).*?"
            r"DAP\s*-\s*(\d+)\s*Kg.*?MOP\s*-\s*(\d+)\s*Kg.*?Urea\s*-\s*(\d+)\s*Kg.*?"
            r"SSP\s*-\s*(\d+)\s*Kg.*?MOP\s*-\s*(\d+)\s*Kg.*?Urea\s*-\s*(\d+)\s*Kg",
            flat_text,
            re.DOTALL
        )
        if rec_match:
            data["recommendations"] = {
                "conditioner": f"{rec_match.group(1)} {T['fertilizers']['unit_tonne_ha']}",
                "combo1_items": {
                    "DAP": f"{rec_match.group(2)} {T['fertilizers']['unit_kg_ha']}",
                    "MOP": f"{rec_match.group(3)} {T['fertilizers']['unit_kg_ha']}",
                    "Urea": f"{rec_match.group(4)} {T['fertilizers']['unit_kg_ha']}"
                },
                "combo2_items": {
                    "SSP": f"{rec_match.group(5)} {T['fertilizers']['unit_kg_ha']}",
                    "MOP": f"{rec_match.group(6)} {T['fertilizers']['unit_kg_ha']}",
                    "Urea": f"{rec_match.group(7)} {T['fertilizers']['unit_kg_ha']}"
                }
            }
        
        return data
    except Exception as e:
        st.error(f"Failed to process PDF: {e}")
        return None

def display_nutrient_levels(nutrients, T):
    """Display all nutrients in a single formatted box."""
    if not nutrients:
        return f"<div class='nutrient-levels-box'><p style='color: #ffffff;'>{T['generic']['nutrient_levels']} not found</p></div>"
    
    nutrient_html = "<div class='nutrient-levels-box'>"
    
    for nutrient in nutrients:
        if isinstance(nutrient, dict):
            name = nutrient.get("name", "Unknown")
            value = nutrient.get("value", "N/A")
            status_text = nutrient.get("status", "OK")
            status_key = nutrient.get("status_key", "OK")
            range_val = nutrient.get("range", "N/A")
        else:
            continue
        
        if status_key == "Low":
            status_class = "status-low"
        elif status_key == "High":
            status_class = "status-high"
        else:
            status_class = "status-ok"

        nutrient_html += f"""<div class='nutrient-row'>
            <div class='nutrient-name'>{name}: {value}</div>
            <div class='nutrient-status'>
                <span class='status-dot {status_class}'></span> {status_text} | {T['status']['range']}: {range_val}
            </div>
        </div>"""
    
    nutrient_html += "</div>"
    return nutrient_html

def translate_text(text, target_lang):
    """Translate text to target language using deep_translator"""
    if target_lang == "en":
        return text
    try:
        return GoogleTranslator(source='auto', target=target_lang).translate(text)
    except Exception:
        return text

def T_heading(text):
    lang = st.session_state.get("language", "en")
    if lang == "en":
        return text
    return translate_text(text, lang)


def retrieve_for_llm(
    question: str,
    session_recs: list,
    crop: str = None,
    disease_keys: list = None,
    chroma_collection=None,
    top_k: int = 4,
    openai_client=None
) -> dict:
    """
    REAL retrieval version:
    - Run HyDE before retrieval
    - Use ChromaDB to retrieve relevant disease knowledge
    - Return BOTH JSON recommendations + retrieved vector docs
    """

    # --- 1. Run HyDE-powered retrieval from Chroma ---
    rag_docs = []
    if chroma_collection is not None:
        try:
            rag_docs = hyde_rag_retrieval(
                user_query=question,
                chroma_collection=chroma_collection,
                top_k=top_k
            )
        except Exception as e:
            print("HyDE retrieval failed:", e)
            rag_docs = []

    # --- 2. Return combined Hybrid RAG context ---
    return {
        "session_recommendations": session_recs or [],
        "retrieved_documents": rag_docs,   # << THIS NOW POPULATES
        "citations": [],
        "meta": {
            "crop": crop,
            "disease_keys": disease_keys,
            "question_sample": question[:400]
        }
    }


# --- OPTIMIZATION: Removed gemini_reranker function entirely ---
# Reranking every document with an LLM is extremely expensive.
# Standard Vector Search + HyDE is sufficient for this use case.


def hyde_rag_retrieval(user_query: str, chroma_collection, top_k: int = 4):
    """
    OPTIMIZED HyDE → Chroma.
    Merged Rewriting + HyDE generation into ONE call.
    Removed per-document summarization loop (massive savings).
    Removed re-ranking loop (massive savings).
    """
    # NOTE: Since the embedding function is loaded separately now, 
    # we need to ensure the query text is vectorized correctly before querying Chroma.
    
    # Access the globally loaded embedding function
    global st_embedding_function
    if st_embedding_function is None:
        raise ValueError("Embedding function is not loaded. Cannot perform vector retrieval.")

    # 1. OPTIMIZED: Combined Rewrite + HyDE Generation (1 API Call)
    try:
        hyde_prompt = (
            "You are an agricultural search assistant. "
            "Rewrite the user's query into clear English agricultural terminology if needed. "
            "Then, generate a short hypothetical answer (~80 tokens) containing facts that might appear in a relevant document. "
            "Output ONLY the hypothetical answer text.\n\n"
            f"USER QUERY: {user_query}"
        )

        model = genai.GenerativeModel("gemini-2.5-flash")
        hyde_response = model.generate_content(hyde_prompt)
        hyde_text = hyde_response.text or user_query

    except:
        hyde_text = user_query   # fallback


    # 2. Main HyDE Retrieval - Convert text to vector using the loaded function
    try:
        hyde_vector = st_embedding_function([hyde_text])[0] # Get the vector for the hyde text
        
        results = chroma_collection.query(
            query_embeddings=[hyde_vector], # Query using the calculated vector
            n_results=top_k
            # NOTE: We do not use query_texts since we rely on the custom embedding function
        )
    except Exception as e:
        print(f"Error during HyDE query embedding/retrieval: {e}")
        results = {"documents": [[]], "metadatas": [[]]}


    # 3. Parse HyDE results
    rag_docs = []
    if results.get("documents") and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i] if results.get("metadatas") else {}
            rag_docs.append({
                "content": doc, # OPTIMIZATION: Use raw content directly. No separate summarization call.
                "source": meta.get("source", "Unknown"),
                "page": meta.get("page", "N/A")
            })


    # 4. FALLBACK — Search using original query if HyDE failed
    if len(rag_docs) == 0:
        try:
            fallback_results = chroma_collection.query(
                query_texts=[user_query],
                n_results=top_k
            )

            if fallback_results.get("documents") and fallback_results["documents"][0]:
                for i, doc in enumerate(fallback_results["documents"][0]):
                    meta = fallback_results["metadatas"][0][i] if fallback_results.get("metadatas") else {}
                    rag_docs.append({
                        "content": doc,
                        "source": meta.get("source", "Unknown"),
                        "page": meta.get("page", "N/A")
                    })
        except Exception as e:
            pass

    # OPTIMIZATION: Return raw docs directly without re-ranking.
    # ChromaDB results are already ranked by similarity.
    return rag_docs



def _merge_do_now_and_detailed(advisory: dict) -> dict:
    """
    Merge do_now_detailed (chemical_control, biological_control, cultural_management)
    into the do_now list, with category headings translated to the user's language.
    """
    if not isinstance(advisory, dict):
        return advisory

    merged = []
    ddd = advisory.get("do_now_detailed") or {}

    if not isinstance(ddd, dict):
        advisory["do_now"] = merged
        return advisory

    # User-selected language
    lang = st.session_state.get("language", "en")

    # Order of sections to merge
    order = [
        ("chemical_control", "Chemical Control"),
        ("biological_control", "Biological Control"),
        ("cultural_management", "Cultural Management"),
    ]

    for key, title in order:
        items = ddd.get(key) or []
        if not items:
            continue

        # 🟢 TRANSLATE CATEGORY HEADING HERE
        if lang != "en":
            heading = translate_text(title, lang) + ":"
        else:
            heading = title + ":"

        merged.append(heading)

        for it in items:
            if isinstance(it, str):
                merged.append(it)

            elif isinstance(it, dict):
                parts = []

                # Use meaningful fields for the display line
                for fld in ("name", "action", "agent", "title"):
                    if it.get(fld):
                        parts.append(str(it.get(fld)))
                        break

                if it.get("dosage"):
                    parts.append(f"{translate_text('Dosage', lang) if lang!='en' else 'Dosage'}: {it.get('dosage')}")
                if it.get("frequency"):
                    parts.append(f"{translate_text('Frequency', lang) if lang!='en' else 'Frequency'}: {it.get('frequency')}")
                if it.get("method"):
                    parts.append(f"{translate_text('Method', lang) if lang!='en' else 'Method'}: {it.get('method')}")
                if it.get("why"):
                    parts.append(f"({it.get('why')})")

                line = " — ".join(parts) if parts else json.dumps(it, ensure_ascii=False)
                merged.append(line)

            else:
                merged.append(str(it))

    advisory["do_now"] = merged
    return advisory




def main():
    # Initialize session state
    if 'selected_language' not in st.session_state:
        st.session_state.selected_language = None
    
    # Language selection popup
    if st.session_state.selected_language is None:
        st.markdown("""
        <style>
        .stApp {
            background: #0E1117;
        }
        .language-popup {
            max-width: 500px;
            width: 90%;
            margin: 3rem auto 0 auto;
        }
        .language-title {
            font-size: 1.8em;
            color: #FAFAFA;
            text-align: center;
            margin-bottom: 2rem;
            font-weight: bold;
        }
        </style>
        <div class="language-popup">
            <div class="language-title">🌐 Select Your Language<br/>अपनी भाषा चुनें</div>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([1,2,1])
        with col2:
            for lang_code, lang_name in LANGUAGE_NAMES.items():
                if st.button(lang_name, key=f"lang_{lang_code}", use_container_width=True):
                    st.session_state.selected_language = lang_code
                    st.rerun()
        st.stop()
    
    # Initialize all session state variables
    if 'language' not in st.session_state: 
        st.session_state.language = st.session_state.selected_language
    
    st.session_state.language = st.session_state.selected_language

    if 'leaf_image' not in st.session_state: 
        st.session_state.leaf_image = None
    if 'shc_data' not in st.session_state: 
        st.session_state.shc_data = None
    if 'disease_result' not in st.session_state: 
        st.session_state.disease_result = None
    if "stream_rag" not in st.session_state:
        st.session_state["stream_rag"] = {}
    if "bot_history" not in st.session_state:
        st.session_state["bot_history"] = []
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "show_chat" not in st.session_state:
        st.session_state["show_chat"] = False
    
    # NEW: Initialize the LLM structured advisory storage
    if "llm_advisory" not in st.session_state:
        st.session_state["llm_advisory"] = None
    
    # Get the correct translation dictionary
    T = TRANSLATIONS.get(st.session_state.language, TRANSLATIONS['en'])
    
    st.set_page_config(page_title=T["page_title"], page_icon="🌾", layout="wide")
    
    # Initialize float feature
    float_init()

    # Load DB and Embedding Function
    # NOTE: chroma_collection and st_embedding_function are now loaded globally.
    global chroma_collection, st_embedding_function
    if chroma_collection is None:
        st.warning("⚠️ Vector Database Not Loaded. Chat functionality will be severely limited until you run the ingestion script.")
    
    # Toggle chat function
    def toggle_chat():
        st.session_state.show_chat = not st.session_state.show_chat
    
    inject_custom_css()
    # Model loading is skipped as per your provided code (USE_MOCK_DETECTOR=True)
    processor, model = None, None
    
    st.markdown(f"<div class='header-title'>{T['main_header']}</div>", unsafe_allow_html=True)
    st.markdown(f"<p class='sub-header'>{T['sub_header']}</p>", unsafe_allow_html=True)
    
    # Language Selector Dropdown
    lang_codes = list(LANGUAGE_NAMES.keys())
    lang_names = list(LANGUAGE_NAMES.values())
    current_lang_index = lang_codes.index(st.session_state.language)
    
    selected_lang_name = st.selectbox(
        label=T["language_prompt"],
        options=lang_names,
        index=current_lang_index
    )
    selected_lang_code = lang_codes[lang_names.index(selected_lang_name)]
    
    if selected_lang_code != st.session_state.language:
        st.session_state.selected_language = selected_lang_code
        st.session_state.language = selected_lang_code
        st.rerun()
    
    # --- START OF CROP BOXES ---
    st.markdown("<br>", unsafe_allow_html=True) 

    # 1. New Heading Line
    header_text = "Specialized Disease Detection Supporting:"
    translated_header = translate_text(header_text, st.session_state.language)

    st.markdown(f"""
    <div style="
        text-align: center;
        font-family: 'Times New Roman', Times, serif;
        color: #2e7d32;
        font-size: 1.6rem;
        font-weight: 600;
        margin-top: 10px;
        margin-bottom: 15px;
    ">
        {translated_header}
    </div>
    """, unsafe_allow_html=True)


    # 2. Define the crops
    crop_names = ["Potato", "Tomato", "Rice", "Wheat", "Bell Pepper"]

    # 3. Create 5 columns
    c1, c2, c3, c4, c5 = st.columns(5)
    cols = [c1, c2, c3, c4, c5]

    # 4. Loop through and create the boxes
    for col, crop in zip(cols, crop_names):
        with col:
            # Translate the name if language is not English
            display_name = translate_text(crop, st.session_state.language)
            st.markdown(f"<div class='crop-box'>{display_name}</div>", unsafe_allow_html=True)
    # --- END OF CROP BOXES ---

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    
    col_left, col_right = st.columns(2, gap="large")
    
    with col_left:
        st.markdown("<div style='margin-top: 4rem;'></div>", unsafe_allow_html=True)
        st.markdown("<div style='max-width: 60%; margin: 0 auto;'>", unsafe_allow_html=True)
        try:
            st.image("farmer.jpg", width=588)
        except FileNotFoundError:
            st.warning("'farmer.jpg' not found. Please add it to your project directory.")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # --- SOIL HEALTH CARD SECTION ---
        if st.session_state.shc_data:
            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
            shc_data = st.session_state.shc_data
            
            st.markdown(f"<h3 class='section-header'>{T['generic']['shc_details']}</h3>", unsafe_allow_html=True)
            
            if shc_data.get("soil_type"):
                st.markdown(f"<h4 class='section-header'>{T['generic']['soil_type']}</h4>", unsafe_allow_html=True)
                st.markdown(f"<div class='result-info'><strong>{shc_data['soil_type']}</strong></div>", unsafe_allow_html=True)
            
            st.markdown(f"<h4 class='section-header'>{T['generic']['nutrient_levels']}</h4>", unsafe_allow_html=True)
            if shc_data.get("nutrients"):
                st.markdown(display_nutrient_levels(shc_data["nutrients"], T), unsafe_allow_html=True)
            
            if shc_data.get("recommendations"):
                st.markdown(f"<h4 class='section-header'>{T['generic']['fertilizer_rec']}</h4>", unsafe_allow_html=True)
                rec = shc_data["recommendations"]
                
                conditioner_html = f"""
                <div class='fertilizer-container'>
                    <div class='soil-conditioner'>{T['fertilizers']['conditioner']} — {rec['conditioner']}</div>
                    <div class='combo-wrapper'>
                        <div class='combo-box'>
                            <div class='combo-title'>{T['fertilizers']['combo1']}</div>
                            <div class='combo-item'>- {T['fertilizers']['dap']}: {rec['combo1_items']['DAP']}</div>
                            <div class='combo-item'>- {T['fertilizers']['mop']}: {rec['combo1_items']['MOP']}</div>
                            <div class='combo-item'>- {T['fertilizers']['urea']}: {rec['combo1_items']['Urea']}</div>
                        </div>
                        <div class='combo-divider'></div>
                        <div class='combo-box'>
                            <div class='combo-title'>{T['fertilizers']['combo2']}</div>
                            <div class='combo-item'>- {T['fertilizers']['ssp']}: {rec['combo2_items']['SSP']}</div>
                            <div class='combo-item'>- {T['fertilizers']['mop']}: {rec['combo2_items']['MOP']}</div>
                            <div class='combo-item'>- {T['fertilizers']['urea']}: {rec['combo2_items']['Urea']}</div>
                        </div>
                    </div>
                </div>
                """
                st.markdown(conditioner_html, unsafe_allow_html=True)
        else:
            # Message if no SHC is uploaded, but only show if leaf image is present to avoid clutter
            if st.session_state.leaf_image:
                st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
                st.markdown(f"<div class='result-info'>{T['generic']['upload_shc_prompt']}</div>", unsafe_allow_html=True)

        # --- PRECAUTIONS / LONG TERM CARE SECTION (Visible below Fertilizer) ---
        # This block is OUTSIDE the SHC if/else to ensure it always shows when disease is detected
        if st.session_state.disease_result and st.session_state.llm_advisory:
            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
            st.markdown(f"<h3 class='section-header'>{T_heading('Prevention & Long-Term Care')}</h3>", unsafe_allow_html=True)
            
            advisory = st.session_state.llm_advisory
            
            if advisory.get("precautions"):
                precautions_html = f"<div class='result-info'><strong>{T_heading('Precautions & Long-Term Care')}:</strong><ul>"
                for step in advisory["precautions"]:
                    precautions_html += f"<li>{step}</li>"
                precautions_html += "</ul></div>"
                st.markdown(precautions_html, unsafe_allow_html=True)

            if advisory.get("why"):
                st.markdown(
                    f"<div class='result-info' style='margin-top: 1rem;'><strong>{T_heading('Why these advisories are given')}:</strong><br>{advisory['why']}</div>",
                    unsafe_allow_html=True
                )

            if advisory.get("sources"):
                sources_html = f"<div class='result-info' style='margin-top: 1rem;'><strong>{T_heading('Sources')}:</strong><ul>"
                for source in advisory["sources"]:
                    name = source.get('name', 'Unknown')
                    published = source.get('published', 'N/A')
                    sources_html += f"<li>{name} ({published})</li>"
                sources_html += "</ul></div>"
                st.markdown(sources_html, unsafe_allow_html=True)
    
    with col_right:
        st.markdown(f"<h2 class='section-header'>{T['upload_prompt']}</h2>", unsafe_allow_html=True)
        uploaded_leaf = st.file_uploader(label=T["upload_prompt"], type=["jpg", "jpeg", "png"], key="leaf_uploader", label_visibility="collapsed")
        
        if uploaded_leaf is not None:
            st.session_state.leaf_image = Image.open(uploaded_leaf).convert("RGB")
            # --- MODIFIED IMAGE CONTAINER START ---
            st.markdown("<div class='leaf-image-container'>", unsafe_allow_html=True)
            st.image(st.session_state.leaf_image, caption=T["uploaded_caption"])
            st.markdown("</div>", unsafe_allow_html=True)
            # --- MODIFIED IMAGE CONTAINER END ---
            
            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
            
            st.markdown(f"<h2 class='section-header'>{T['shc_prompt']}</h2>", unsafe_allow_html=True)
            uploaded_pdf = st.file_uploader(label=T["shc_prompt"], type=["pdf"], key="shc_uploader", label_visibility="collapsed")
            
            if uploaded_pdf is not None:
                pdf_key = uploaded_pdf.name + str(uploaded_pdf.size)
                
                if 'last_pdf_key' not in st.session_state or st.session_state.last_pdf_key != pdf_key:
                    with st.spinner(T["shc_analysis_spinner"]):
                        shc_data = extract_detailed_shc_data(uploaded_pdf, T)
                    
                    if shc_data and (shc_data.get("nutrients") or shc_data.get("recommendations")):
                        st.session_state.shc_data = shc_data
                        st.session_state.last_pdf_key = pdf_key
                        st.markdown(f"<div class='result-success'>{T['shc_success']}</div>", unsafe_allow_html=True)
                    else:
                        st.session_state.shc_data = None
                        st.markdown(f"<div class='result-info'>{T['shc_error']}</div>", unsafe_allow_html=True)
                elif st.session_state.shc_data:
                    st.markdown(f"<div class='result-success'>{T['shc_success']}</div>", unsafe_allow_html=True)
            
            if st.session_state.shc_data and st.session_state.shc_data.get("location"):
                st.markdown(f"<div class='result-info'><strong>{T['generic']['location']}</strong> {st.session_state.shc_data['location']}</div>", unsafe_allow_html=True)
            
            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
            
            # --- MODIFIED DETECTION BUTTON LOGIC START ---
            if st.button(T["detect_button"], type="primary", use_container_width=True):
                with st.spinner(T["analysis_spinner"]):
                    
                    # Ensure ChromaDB is loaded for RAG
                    if chroma_collection is None:
                        st.error("Cannot perform full analysis. Vector Database is not loaded. Please run ingestion script.")
                        # Proceed with simple mock detection to allow the UI to continue
                        pred_label = "Tomato_Early_blight (DB Error)"
                        detected = [(pred_label, 0.0)]
                    else:
                        # load model once
                        model_vit, transform_vit, classes_vit = load_trained_model("leaf_model_ultra_clean.pth")
                        # run VIT prediction 
                        pred_label, pred_conf = predict_leaf_disease(
                            model_vit,
                            transform_vit,
                            classes_vit,
                            st.session_state.leaf_image
                        )
                        # skip N / P / K Deficiencies
                        SKIP = {
                            "nitrogen", "nitrogen_n",
                            "phosphorus", "phosphorus_p",
                            "potassium", "potassium_k",
                            "n", "p", "k"
                        }
                        if pred_label.lower() in SKIP:
                            st.error("⚠️ N/P/K deficiency detected — Skipped as requested.")
                            st.stop()
                        
                        # Convert ViT output → RAG format for your system
                        detected = [(pred_label, float(pred_conf))]

                    # Load JSON cures from json_disease folder
                    stream_rag = load_demo_stream_rag(detected, crop_hint="tomato")
                    st.session_state["stream_rag"] = stream_rag

                    disease_name = pred_label.replace("_", " ")
                    
                    # Prepare RAG context for Gemini
                    session_recs = stream_rag.get("recommendations", [])
                    crop = stream_rag.get("shc", {}).get("crop")
                    disease_keys = [r.get("disease_name") for r in session_recs if r.get("disease_name")]
                    llm_question = (
                        f"What are the immediate steps and precautions for the detected disease "
                        f"{disease_name} on {crop or 'crop'}?"
                    )
                    
                    # Query vector DB
                    context = retrieve_for_llm(
                        question=llm_question,
                        session_recs=session_recs,
                        crop=crop,
                        disease_keys=disease_keys,
                        top_k=4,
                        chroma_collection=chroma_collection
                    )
                    
                    # Ask Gemini to generate structured JSON advisory
                    try:
                        # 1. OPTIMIZATION: Get Target Language
                        target_lang = st.session_state.get("language", "en")
                        
                        # 2. OPTIMIZATION: Call Gemini ONCE (Generated + Translated)
                        # We pass target_lang so it generates the JSON values in that language directly
                        advisory_json = call_gemini_structured(llm_question, context, target_lang=target_lang)
                        
                        # (Removed separate translate_gemini_json call)
                        
                        # 3. Merge do_now_detailed into do_now with translated headings
                        advisory_json = _merge_do_now_and_detailed(advisory_json)
                        
                        # 4. Store the translated advisory
                        st.session_state.llm_advisory = advisory_json
                        st.session_state.disease_result = (
                            disease_name, 
                            advisory_json.get("precautions", ["No precautions found"])
                        )
                        
                    except Exception as e:
                        st.error(f"LLM advisory generation failed: {e}")
                        advisory_json = {
                            "do_now": ["Could not generate advisory due to error."],
                            "precautions": [],
                            "why": "",
                            "sources": []
                        }
                        st.session_state.llm_advisory = advisory_json
                        st.session_state.disease_result = (disease_name, [])
                    
                    # 5. FORCE RERUN to update UI
                    st.rerun()

        # --- MODIFIED DISPLAY RESULTS LOGIC START ---
        if st.session_state.disease_result:
            st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
            st.markdown(f"<h2 class='section-header'>{T['results_header']}</h2>", unsafe_allow_html=True)
            disease_name, _ = st.session_state.disease_result 

            st.markdown(f"<div class='result-success'><strong>{T['disease_detected']}</strong> {disease_name.replace('_', ' ')}</div>", unsafe_allow_html=True)

            # --- MOVED IMMEDIATE ACTIONS BLOCK HERE (RIGHT COLUMN) ---
            advisory = st.session_state.get("llm_advisory", {})

            if advisory.get("do_now"):
                do_now_html = f"<div class='result-info'><strong>{T_heading('Immediate Actions (Do Now)')}:</strong><ul>"
                for step in advisory["do_now"]:
                    if isinstance(step, str) and step.rstrip().endswith(":"):
                        do_now_html += f"<br><strong>{step}</strong>"
                    else:
                        do_now_html += f"<li>{step}</li>"
                do_now_html += "</ul></div>"
                st.markdown(do_now_html, unsafe_allow_html=True)
            # --- END IMMEDIATE ACTIONS BLOCK ---
        
        # Show prompt to upload leaf if none uploaded
        if uploaded_leaf is None:
            st.markdown(f"<div class='result-info'>{T['generic']['upload_leaf_prompt']}</div>", unsafe_allow_html=True)
            
    # ============== FLOATING CHAT INTERFACE ==============
    
    # Chat toggle button
    button_container = st.container()
    with button_container:
        if st.session_state.show_chat:
            if st.button("✕", key="close_btn", type="primary"):
                toggle_chat()
                st.rerun()
        else:
            if st.button("💬", key="open_btn", type="primary"):
                toggle_chat()
                st.rerun()

        button_css = float_css_helper(
            width="60px",
            height="60px",
            right="2rem",
            bottom="2rem",
            transition=0,
            z_index="999999"
        )
        button_container.float(button_css)

   # Chat interface
    if st.session_state.show_chat:
        chat_container = st.container()

        with chat_container:
            st.markdown("### 💬 Chat")
            st.markdown("---")

            # 1. Display chat messages inside a scrollable area
            chat_messages = st.container()
            with chat_messages:
                for message in st.session_state.messages:
                    # Differentiate styling for user vs assistant
                    if message['role'] == 'user':
                        st.markdown(f"**You:** {message['content']}")
                    else:
                        st.markdown(f"**Assistant:** {message['content']}")
                st.markdown("<br>", unsafe_allow_html=True) # Spacer

            # 2. Input Area (Voice + Text)
            st.markdown("---")
            col_audio, col_text = st.columns([1, 5])

            # A. Voice Input
            with col_audio:
                audio_bytes = audio_recorder(
                    text="",
                    icon_size="2x",
                    neutral_color="#66bb6a",
                    recording_color="#d32f2f",
                )

            # Initialize user_input
            user_input = None

            # Logic: Check audio first
            if audio_bytes:
                audio_hash = hash(audio_bytes)
                if "last_audio_hash" not in st.session_state:
                    st.session_state.last_audio_hash = None
                
                if st.session_state.last_audio_hash != audio_hash:
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                            tmp_file.write(audio_bytes)
                            tmp_path = tmp_file.name

                        r = sr.Recognizer()
                        with sr.AudioFile(tmp_path) as source:
                            audio_data = r.record(source)
                        
                        try:
                            user_input = r.recognize_google(audio_data, language=st.session_state.language)
                        except sr.UnknownValueError:
                            user_input = r.recognize_google(audio_data, language="en-IN")
                        except Exception:
                            user_input = "Could not understand audio"

                        os.unlink(tmp_path)
                        st.session_state.last_audio_hash = audio_hash
                        
                    except Exception as e:
                        st.error(f"Audio error: {e}")

            # B. Text Input (FIX: Using st.form instead of st.chat_input)
            with col_text:
                with st.form(key="chat_form", clear_on_submit=True):
                    # This keeps the input INSIDE the floating box
                    text_input = st.text_input(
                        label=T["chat_placeholder"], 
                        placeholder="Type here...", 
                        label_visibility="collapsed"
                    )
                    # Invisible submit button allows "Enter" to submit
                    submit_clicked = st.form_submit_button("Send", use_container_width=True)

            # Logic: If text was submitted via form
            if submit_clicked and text_input:
                user_input = text_input

            # 3. Processing Logic (Same as before)
            if user_input:
                st.session_state.messages.append({"role": "user", "content": user_input})

                # Prepare Context
                stream_rag = st.session_state.get("stream_rag", {})
                session_recs = stream_rag.get("recommendations", [])
                crop = stream_rag.get("shc", {}).get("crop") if stream_rag.get("shc") else None
                disease_keys = [r.get("disease_name") for r in session_recs if r.get("disease_name")]

                detected_disease = None
                if st.session_state.get("disease_result"):
                    detected_disease = st.session_state["disease_result"][0]

                if detected_disease:
                    user_input_context = f"(Detected disease: {detected_disease}) {user_input}"
                else:
                    user_input_context = user_input

                # Get Response
                with st.spinner("..."):
                    try:
                        context = retrieve_for_llm(
                            question=user_input_context,
                            session_recs=session_recs,
                            crop=crop,
                            disease_keys=disease_keys,
                            top_k=4,
                            chroma_collection=chroma_collection
                        )
                        answer_text = call_gemini_chat(user_input_context, context, chroma_collection)
                    except Exception as e:
                        answer_text = "Sorry, I encountered an error connecting to the AI."

                st.session_state.messages.append({"role": "assistant", "content": answer_text})
                
                # Force rerun to show new message immediately
                st.rerun()

            # Apply Floating CSS
            chat_css = float_css_helper(
                width="24rem",  # Slightly wider
                height="35rem", # Slightly taller
                right="2rem",
                bottom="6rem",  # Moved up slightly to clear the FAB
                background="#ffffff",
                border="1px solid #ddd",
                border_radius="12px",
                padding="1rem",
                box_shadow="0 8px 24px rgba(0,0,0,0.2)",
                overflow_y="auto",
                z_index="999998"
            )
            chat_container.float(chat_css)

def call_gemini_chat(user_query: str, context: dict, chroma_collection=None):
    """Simplified RAG chat with target language translation"""
    
    # NOTE: Since we fixed load_vector_db to load the embedding function globally, 
    # the hyde_rag_retrieval now works based on the global state.

    # Direct retrieval 
    try:
        # We now use the hyde_rag_retrieval function to get the documents, 
        # as it handles the embedding function internally.
        rag_docs = retrieve_for_llm(user_query, [], chroma_collection=chroma_collection).get("retrieved_documents", [])
        
        docs_text = ""
        for doc in rag_docs:
             docs_text += f"\nContent: {doc.get('content', 'N/A')}\nSource: {doc.get('source', 'Unknown')}\n---\n"
        
        if not docs_text:
            docs_text = "No specific documents found."

    except Exception as e:
        docs_text = f"Retrieval error: {e}"

    # Get target language
    target_lang = st.session_state.get("language", "en")
    
    # Language mapping for Gemini (ISO 639-1 codes)
    lang_map = {
        "te": "Telugu",
        "hi": "Hindi", 
        "kn": "Kannada",
        "ta": "Tamil",
        "ml": "Malayalam",
        "gu": "Gujarati",
        "bn": "Bengali",
        "pa": "Punjabi",
        "en": "English"
    }
    
    target_language_name = lang_map.get(target_lang, "English")

    # Modified prompt with language instruction
    prompt = f"""You are a helpful agricultural advisor.

Retrieved Information:
{docs_text}

Farmer's Question: {user_query}

IMPORTANT: Respond in {target_language_name} language.

Provide a helpful answer based on the information above. If the information doesn't directly answer the question, provide general agricultural advice related to the topic."""

    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    
    answer_text = response.text if hasattr(response, "text") else str(response)
    
    # Fallback translation if Gemini doesn't respond in target language
    if target_lang != "en":
        try:
            # Verify if response is in target language by checking for English-only characters
            # If mostly English, force translate
            answer_text = translate_text(answer_text, target_lang)
        except:
            pass
    
    return answer_text


if __name__ == "__main__":
    main()


