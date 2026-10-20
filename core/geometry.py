import numpy as np

def calculate_angle(a, b, c):
    """
    Üç nokta arasındaki açıyı (derece cinsinden) hesaplar.
    b: Ortadaki tepe noktası (örneğin dirsek veya diz)
    a, c: Yan noktalar (örneğin omuz ve bilek)
    """
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)

    # 2D veya 3D vektör kontrolü
    ba = a - b
    bc = c - b

    # Skaler çarpım ve normlar
    dot_product = np.dot(ba, bc)
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba == 0 or norm_bc == 0:
        return 0.0

    cosine_angle = dot_product / (norm_ba * norm_bc)
    # Sayısal yuvarlama hataları için [-1.0, 1.0] aralığına kırp
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine_angle))
    return float(angle)


def calculate_inclination(p1, p2):
    """
    İki nokta arasındaki dikey eğim açısını (yerçekimine/dikey eksene göre) hesaplar.
    Örn: Sırtın ne kadar dik olduğu (kalça ile omuz arası).
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    # Dikey eksen ile açı (derece)
    angle = np.degrees(np.arctan2(abs(dx), abs(dy)))
    return float(angle)
