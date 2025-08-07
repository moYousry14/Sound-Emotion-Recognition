import tkinter as tk
from tkinter import filedialog
from PIL import ImageTk, Image
import librosa
import numpy as np
from tensorflow.keras.models import load_model

emotion_model = load_model("/Users/mohamedyousry/Desktop/Code_Alpha/SER_model.h5")

emotions_emojis = {
    "neutral": "😐",
    "calm": "😌",
    "happy": "😄",
    "sad": "😢",
    "angry": "😡",
    "fearful": "😨",
    "disgust": "🤢",
    "surprised": "😲"
}

def recognize_emotion():
    file_path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav")])
    
    if file_path:
        data, sample_rate = librosa.load(file_path, duration=2.4, offset=0.6)
        features = get_features(data, sample_rate)
        
        if len(features) > 0:
            features = np.expand_dims(features, axis=0)
            features = np.expand_dims(features, axis=3)
            features = np.swapaxes(features, 1, 2)
            
            prediction = emotion_model.predict(features)
            emotion_index = np.argmax(prediction)
            predicted_emotion = get_emotion(emotion_index + 1)
            
            emotion_label.configure(text=predicted_emotion, fg="blue")
            emoji_label.configure(text=emotions_emojis[predicted_emotion])

def get_features(data, sr):
    mfcc = librosa.feature.mfcc(y=data, sr=sr)
    return mfcc

def get_emotion(number):
    info = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry", 6: "fearful", 7: "disgust", 8: "surprised"}
    return info[number]

window = tk.Tk()
window.title("Speech Emotion Recognition")
window.geometry("400x400")

title_label = tk.Label(window, text="Speech Emotion Recognition", font=("Arial", 16, "bold"), fg="#333")
title_label.pack(pady=20)

button = tk.Button(window, text="Select Audio File", command=recognize_emotion, font=("Arial", 12), bg="#00796b", fg="white", relief="raised", bd=3)
button.pack(pady=10)

emotion_label = tk.Label(window, text="", font=("Arial", 20, "bold"), fg="#333")
emotion_label.pack(pady=20)

emoji_label = tk.Label(window, text="", font=("Arial", 60))
emoji_label.pack(pady=20)

footer_label = tk.Label(window, text="Developed by Mohamed Yousry", font=("Arial", 10), fg="#555")
footer_label.pack(side="bottom", pady=10)

window.mainloop()
