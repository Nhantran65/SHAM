import timm

model = timm.create_model(
    model_name='convnext_base',
    pretrained=True,
    num_classes=3  # 3-class classification
).to('cuda')

print(model)