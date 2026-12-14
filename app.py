import streamlit as st
import librosa
import numpy as np
import joblib
import tempfile

st.set_page_config(
    page_title="AI Voice Detector",
    page_icon="🎙️"
)

st.title("🎙️ AI Voice Detector")
st.write("上傳音訊，讓模型進行初步分類。")

@st.cache_resource
def load_model():
    return joblib.load("voice_model (1).pkl")

model = load_model()

uploaded_file = st.file_uploader(
    "請上傳聲音檔案",
    type=["mp3", "wav"]
)

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(
        suffix=".audio"
    ) as temp_file:
        temp_file.write(uploaded_file.getvalue())
        temp_file.flush()

        audio, sr = librosa.load(
            temp_file.name,
            sr=22050,
            mono=True
        )

    if len(audio) == 0:
        st.error("無法讀取音訊，請更換檔案。")
    else:
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=13
        )

        features = np.mean(
            mfcc,
            axis=1
        ).reshape(1, -1)

        prediction = model.predict(features)[0]

        if prediction == 1:
            st.success("判斷結果：AI 生成聲音")
        else:
            st.success("判斷結果：真人錄音")

        st.caption(
            "此模型為初步實驗分類器，結果不代表聲音來源的可靠證明。"
        )
