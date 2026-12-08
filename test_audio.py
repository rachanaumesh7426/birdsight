import birdnet

def main():
    model = birdnet.load("acoustic", "3.0", "onnx")
    predictions = model.predict("samples/test.mp3")
    predictions.to_csv("predictions.csv")
    print(open("predictions.csv").read()[:1500])

if __name__ == "__main__":
    main()