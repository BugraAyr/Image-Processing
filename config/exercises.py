"""
Farklı spor ve egzersiz türleri için açı ve form kuralları.
İstediğiniz zaman buraya yeni sporlar (örneğin tenis servisi, boks gardı vb.) ekleyebilirsiniz.
"""

EXERCISE_CONFIGS = {
    "yoga_warrior2": {
        "name": "Yoga - Savaşçı 2 (Warrior II)",
        "type": "static",
        "description": "Kollar yere paralel, ön bacak 90 derece bükülü, arka bacak düz.",
        "rules": [
            {
                "id": "front_knee",
                "label": "Ön Diz Açısı",
                "points": ["LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"],
                "target_angle": 90,
                "tolerance": 15,
                "warn_low": "Ön dizini çok büktün, biraz kaldır!",
                "warn_high": "Ön dizini 90 dereceye kadar bük!"
            },
            {
                "id": "back_leg",
                "label": "Arka Bacak Düzlüğü",
                "points": ["RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"],
                "target_angle": 175,
                "tolerance": 15,
                "warn_low": "Arka bacağını düz tut, dizini kırma!",
                "warn_high": "Arka bacağını kitleme, doğal düz tut."
            },
            {
                "id": "left_arm",
                "label": "Sol Kol Paralelliği",
                "points": ["LEFT_HIP", "LEFT_SHOULDER", "LEFT_ELBOW"],
                "target_angle": 90,
                "tolerance": 15,
                "warn_low": "Sol kolunu omuz hizasına kaldır!",
                "warn_high": "Sol kolunu fazla kaldırdın, omuz hizasına indir!"
            },
            {
                "id": "right_arm",
                "label": "Sağ Kol Paralelliği",
                "points": ["RIGHT_HIP", "RIGHT_SHOULDER", "RIGHT_ELBOW"],
                "target_angle": 90,
                "tolerance": 15,
                "warn_low": "Sağ kolunu arkaya doğru omuz hizasında tut!",
                "warn_high": "Sağ kolunu omuz hizasına indir!"
            }
        ]
    },

    "yoga_tree": {
        "name": "Yoga - Ağaç Duruşu (Tree Pose)",
        "type": "static",
        "description": "Tek ayak üzerinde denge, diğer ayak kasıkta/iç bacakta, eller göğüste veya yukarıda.",
        "rules": [
            {
                "id": "standing_leg",
                "label": "Destek Bacağı",
                "points": ["LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"],
                "target_angle": 175,
                "tolerance": 12,
                "warn_low": "Taşıyıcı bacağını düz ve güçlü tut!",
                "warn_high": "Dizini geriye kitleme."
            },
            {
                "id": "bent_knee",
                "label": "Bükülü Diz Açısı",
                "points": ["RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"],
                "target_angle": 45,
                "tolerance": 25,
                "warn_low": "Bükülü ayağını iç bacağına yerleştir.",
                "warn_high": "Bükülü dizini dışarı doğru aç!"
            }
        ]
    },

    "fitness_squat": {
        "name": "Fitness - Squat (Çömelme)",
        "type": "dynamic",
        "description": "Dizler 90 dereceye inmeli, gövde aşırı öne yatmamalı.",
        "rules": [
            {
                "id": "left_knee",
                "label": "Sol Diz Açısı",
                "points": ["LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"],
                "target_angle": 90,
                "tolerance": 20,
                "warn_low": "Çok fazla çöktün, 90 derecede kal!",
                "warn_high": "Yeterince çökmedin, kalçanı biraz daha indir!"
            },
            {
                "id": "right_knee",
                "label": "Sağ Diz Açısı",
                "points": ["RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"],
                "target_angle": 90,
                "tolerance": 20,
                "warn_low": "Çok fazla çöktün!",
                "warn_high": "Kalçanı diz hizasına kadar indir!"
            },
            {
                "id": "torso_lean",
                "label": "Gövde / Sırt Açısı",
                "points": ["LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"],
                "target_angle": 85,
                "tolerance": 25,
                "warn_low": "Göğsünü dik tut, öne çok fazla yatma!",
                "warn_high": "Sırtını gergin ve kontrollü tut!"
            }
        ]
    },

    "basketball_shot": {
        "name": "Basketbol - Şut Formu (Set Point)",
        "type": "dynamic",
        "description": "Şut cebinde dirsek yaklaşık 90 derece, bilek geriye bükülü, omuz kalkık.",
        "rules": [
            {
                "id": "shooting_elbow",
                "label": "Şut Dirsek Açısı (L Formu)",
                "points": ["RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"],
                "target_angle": 90,
                "tolerance": 15,
                "warn_low": "Dirseğini çok kırdın, topu kafanın arkasına alma!",
                "warn_high": "Dirseğini 90 derecelik L pozisyonuna getir!"
            },
            {
                "id": "shoulder_elevation",
                "label": "Omuz Yüksekliği",
                "points": ["RIGHT_HIP", "RIGHT_SHOULDER", "RIGHT_ELBOW"],
                "target_angle": 90,
                "tolerance": 20,
                "warn_low": "Şut dirseğini yukarı kaldır, göğsünde bırakma!",
                "warn_high": "Omzunu doğal tut, aşırı zorlama."
            }
        ]
    },

    "football_strike": {
        "name": "Futbol - Şut / Vuruş Formu",
        "type": "dynamic",
        "description": "Destek bacağı hafif bükülü, gövde topun üzerinde öne hafif eğik.",
        "rules": [
            {
                "id": "support_knee",
                "label": "Destek Bacak Dizi",
                "points": ["LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"],
                "target_angle": 150,
                "tolerance": 20,
                "warn_low": "Destek dizini çok fazla kırma, güç kaybedersin!",
                "warn_high": "Destek dizini düz kitleme, hafif bükülü olsun!"
            },
            {
                "id": "torso_lean",
                "label": "Gövde Eğimi",
                "points": ["LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"],
                "target_angle": 160,
                "tolerance": 20,
                "warn_low": "Gövdeni çok fazla arkaya atma, top havaya dikilir!",
                "warn_high": "Gövdeni topun üzerine doğru hafif eğ!"
            }
        ]
    }
}
