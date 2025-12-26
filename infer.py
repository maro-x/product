
from transformers import pipeline


classifier_googlebase = pipeline("image-classification", model = 'notebooks/my_model_0')
classifier_facebook = pipeline("image-classification", model = 'notebooks/my_model_1')
classifier_googlelarge = pipeline("image-classification", model = 'notebooks/my_model_2')



def classify_image(image_path, model_name="googlebase"):
    
    if model_name == "googlebase":
        return classifier_googlebase(image_path)
    elif model_name == "facebook":
        return classifier_facebook(image_path)
    elif model_name == "googlelarge":
        return classifier_googlelarge(image_path)
    else:
        raise ValueError("Invalid model name")
    




if __name__ =='__main__':
    preds = classify_image ('C:/Users/DELL/OneDrive/Desktop/download.jfif')
    print (preds)