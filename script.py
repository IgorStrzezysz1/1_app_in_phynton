from transformers import pipeline
from PIL import Image

classifier = pipeline(
    "image-classification",
    model="google/vit-base-patch16-224"
)

def czy_to_kon(sciezka_do_obrazu: str) -> bool:
    try:
        obraz = Image.open(sciezka_do_obrazu).convert("RGB")
        wyniki = classifier(obraz)

        print("Top wyniki modelu:")
        for wynik in wyniki[:5]:
            print(f"{wynik['label']} -> {wynik['score']:.4f}")

        etykiety_konia = ["horse", "sorrel"]

        for wynik in wyniki[:5]:
            label = wynik["label"].lower()
            if any(etykieta in label for etykieta in etykiety_konia):
                return True

        return False

    except Exception as e:
        print("Błąd:", e)
        return False


sciezka = r"C:\Users\mikes\Desktop\zdjecia koni\01_001.png"

if czy_to_kon(sciezka):
    print("Na obrazku jest koń.")
else:
    print("Na obrazku nie ma konia.")