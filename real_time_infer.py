# real_time_infer.py
import cv2
import torch
import joblib
from torchvision import transforms
from cnn_model import SimpleCNN
from config import DEVICE, IMG_SIZE, FEATURE_DIM, MODEL_DIR

EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def load_models():
    cnn = SimpleCNN(output_features=FEATURE_DIM)
    cnn.load_state_dict(torch.load(f"{MODEL_DIR}/cnn.pth", map_location=DEVICE))
    cnn.eval()

    svm = joblib.load(f"{MODEL_DIR}/svm.pkl")
    return cnn.to(DEVICE), svm

def preprocess_face(face_img):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Grayscale(),
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor()
    ])
    return transform(face_img).unsqueeze(0)

def start_camera_inference():
    cnn, svm = load_models()

    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray_frame, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray_frame[y:y + h, x:x + w]
            face_tensor = preprocess_face(face).to(DEVICE)

            with torch.no_grad():
                feature = cnn(face_tensor)
                pred = svm.predict(feature.cpu().numpy())
                emotion = EMOTIONS[int(pred[0])]

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, emotion, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow('Real-Time Emotion Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    start_camera_inference()
