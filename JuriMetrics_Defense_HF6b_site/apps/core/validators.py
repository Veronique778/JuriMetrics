import math


def normalize_feature_map(value):
    if not isinstance(value, dict):
        return {}, ["Структуровані ознаки мають бути JSON-об'єктом."]
    errors = []
    if len(value) > 20:
        errors.append("Дозволено не більше 20 структурованих ознак.")
    normalized = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key.strip() or len(key.strip()) > 80:
            errors.append("Ключі ознак мають бути непорожнім текстом до 80 символів.")
            continue
        if item is None or item == "":
            continue
        if not isinstance(item, (str, int, float, bool)):
            errors.append("Значення ознак мають бути текстом, числом або булевим значенням.")
            continue
        if isinstance(item, float) and not math.isfinite(item):
            errors.append(f"Значення ознаки «{key}» має бути скінченним числом.")
            continue
        item = str(item).strip()
        if len(item) > 255:
            errors.append(f"Значення ознаки «{key}» перевищує 255 символів.")
            continue
        normalized[key.strip()] = item
    return normalized, errors