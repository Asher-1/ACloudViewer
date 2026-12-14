#!/usr/bin/env python3
"""Convert pinned YOLO models with the existing GGML graph.

The clean ultralytics-ggml checkout supplies topology and GGUF serialization.
Every learned convolution is uniquely matched, then replaced by the official
ONNX parameters, including PSA and mask-prototype convolutions. Small BN
fusion differences are allowed only when identifying a parameter, never in the
written F32 payload. ONNX is an offline input, not an application runtime.
Conversion does not establish inference, backend, or release qualification.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

SOURCE_REVISION = "52017c623014d5c8f23bce90761d9f1df9a8a9e1"
CONVERTER_REVISION = "7c3e610a2a1f05c2be533e63a6f91e547bd17398"
CONVERTER_FILE = "cpp_ggml/scripts/convert_yolo_to_gguf.py"
CONFIG_FILE = "anylabeling/configs/auto_labeling/yolo11s.yaml"
PINS = {
    "source":
        "2d0b24121b2c02f3ef543f96f51f356b2b38ab9bdd0a7dd6d1e151cc02820853",
    "checkpoint":
        "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
    "config":
        "971aeaa8434e84b411cce36ee439755f9f4ca38593e0513f6ed564a76348178a",
    "converter":
        "54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9",
}
SEGMENT_PINS = {
    "source":
        "bbb24cf2a4fda2327a0cf56592bfce714ee46fc2ca9a57174ed90d60563ecd9b",
    "checkpoint":
        "1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3",
    "config":
        "3c8c96edb2b5a0d5844b59579a4aa7da93aeb0a0c8bbbb5571103c6b2a52a531",
    "converter":
        PINS["converter"],
}
POSE_PINS = {
    "source":
        "ef8783f0d15c28e14c488cdba8088dd94b8c47eb52a27459d6ce2ece17dec454",
    "checkpoint":
        "1060bda4a27012060eca246f9b2adeea22eabb045a1e58f8d229be29b7ebc2ba",
    "config":
        "154bfc419302620bdab683c07969d0bdbdb48145bec3d074450a65238a418d83",
    "converter":
        PINS["converter"],
}
OBB_PINS = {
    "source":
        "c4eb592ac329e0169c976b428b35b7d0259d9609141bf6efc887bab43ae90f16",
    "checkpoint":
        "43fa63102922e0701501241b307420d24fc55e080816888b18bf8c6f96b1a45a",
    "config":
        "396c68f362e788cc99f7c08f91afbff15934fc6fb74ad0766c82f8e74cf370cb",
    "converter":
        PINS["converter"],
}
CLASSIFY_PINS = {
    "source":
        "6ee033071a02830c93d4b923289e67504d16fd27f2907b9f494d203c3b0ab183",
    "checkpoint":
        "e2b605d1c8c212b434a75a32759a6f7adf1d2b29c35f76bdccd4c794cb653cf2",
    "config":
        "bef54b74739137390cfeef3380cff2e74b26fe66d37e0d5af7f4c94a71cbb6dd",
    "converter":
        PINS["converter"],
}

NATIVE_CLASSIFY_PINS = {
    "resnet50-cls": {
        "source":
            "0892020811f9ff566426b4a3e1e77b83619147e6cdaedfdf8d9fd064474e17d0",
        "config":
            "b984bdc08c512c83e5e1cca1b1e423234fb3e40a88824c98801294e2d38fbb89",
        "converter":
            PINS["converter"],
        "config_name":
            "yolov5s_resnet50",
    },
    "yolov5s-cls": {
        "source":
            "81bb37dc4158b1acd201e96a3c74ad7ffaa59b7a9db96e6e18ed486d38d8abc3",
        "config":
            "27b15353f3dd34bdc116b06d85bea0c3bb672b41987ff81dcc2bc82f2f897980",
        "converter":
            PINS["converter"],
        "config_name":
            "yolov5s_cls",
    }
}

FROZEN_WORLD_PINS = {
    "yolov8l-worldv2-cc3m": {
        "source":
            "5eab689e16955225a1f96660f44afaf5d886656fb8839319ba60620778acb8df",
        "config":
            "a36e0164df510931d106ebe9a0f88172cf8aa1ba4bac984e174da69c00f94bdf",
        "converter":
            PINS["converter"],
        "config_name":
            "yolov8l_worldv2_cc3m",
    },
}

HYPER_PINS = {
    "hyper-yolos": {
        "source":
            "2c4aff568ab4e4a13d4808d1ebc8df39b91a956a1295d4021e883d2c67f2029c",
        "config":
            "7da20551d6bed8677b5ff21d045748d607114bc20c57c36a7e50fa94be67d837",
        "converter":
            PINS["converter"],
        "config_name":
            "hyper_yolos",
    },
    "hyper-yolos-seg": {
        "source":
            "598d5b5fc0ab5ad50c2e9e0e5c3d149d7cbc8ab76d6c2ccaf3184a776a1e0ca7",
        "config":
            "ea1d8720f337162c93ac4163588eb2a5cb56511dc56a13d305e0a78901d7e0ec",
        "converter":
            PINS["converter"],
        "config_name":
            "hyper_yolos_seg",
    },
}

TRAINED_OBB_PINS = {
    'yolo11s-car-bus-obb': {
        'source':
            '866cd3ee41978f019e69482c426a67751a01abb65c88672c57cc8cc15ccb3173',
        'config':
            '65f8e1634bedbf2387ec72d72317d3feb2688b3d39796fab8e3b315b065d30a3',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'topology':
            '147a3bc56ae129d3760419f6c5d674f7d4f635ca9c5098aec90d1aeb376faea6',
        'config_name':
            'yolo11s_obb_botsort',
        'topology_file':
            'ultralytics/cfg/models/11/yolo11-obb.yaml',
        'scale':
            's'
    },
    'yolov8n-car-bus-obb': {
        'source':
            '1ddc3a3bdf737630cc01552d1ff2db09ffa311f0362a4256ac8087884d56d518',
        'config':
            '28d418706bd880a988dd2d85c6cebc2ce3b62babad343f14d8617d812e229a66',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'topology':
            '3b0967731e6978a053368df18646d5c73ff5aa5cd5251e19db335ea11fcd0f18',
        'config_name':
            'yolov8n_obb_botsort',
        'topology_file':
            'ultralytics/cfg/models/v8/yolov8-obb.yaml',
        'scale':
            'n'
    }
}

YOLOV6_FACE_PINS = {
    "yolov6lite-s-face": {
        "source":
            "1eb824269128649a75a7e8925e10a13424453b1bfae6f643438b77c24d438d07",
        "config":
            "e9171685580cb4f293f3d37b5d4e31057d41379b42ac80a06dd9697a536c6927",
        "converter":
            PINS["converter"],
        "config_name":
            "yolov6lite_s_face",
    },
    "yolov6lite-m-face": {
        "source":
            "e1e2272534225d6e38f1a7fcb69a8d86d9250b768124d310219c45fbde31aacd",
        "config":
            "e2842660b5aa99a211dc66d29d42086578b21feec253f484f58064424de10aca",
        "converter":
            PINS["converter"],
        "config_name":
            "yolov6lite_m_face",
    },
    "yolov6lite-l-face": {
        "source":
            "f451229ee3218704cf8ffbb6333c33cbc4ebd348bf824aef291c7aa4091af8c8",
        "config":
            "0f9a40ae112f1f42b582d9e6aa8b7e4e2007446ccb0c47c960b2fb538902709a",
        "converter":
            PINS["converter"],
        "config_name":
            "yolov6lite_l_face",
    },
}

YOLOV6_PINS = {
    'yolov6l_mbla': {
        'source':
            '31a0aabf234fa18801c8fe6e556aa4753c24b83a7bec5a51a1e50c37074581aa',
        'config':
            '2f7d890376838ea5e03baddd6f713ea5e9074b2aa2806a9f100b3990458d5484',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov6l_mbla'
    },
    'yolov6m_mbla': {
        'source':
            'b2f3771a04fd91ee8f549890057c39c8fe5c0a6c675e56200a5373d04bc7dcfd',
        'config':
            'cf7dd0dbc516e8001a8094bac2c58bebffd2a82004c25c139857a5e1554bffe3',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov6m_mbla'
    },
    'yolov6s': {
        'source':
            '30f8d0afa57e2b28905e572416e2b75913f7d9b1269b725edbe58a24cbd52333',
        'config':
            '29447e0dbf857ff62c9222625c5c9f7b3b44ca50c4ad8d87ed1626c65aaa4552',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov6s'
    },
    'yolov6s6': {
        'source':
            '60ad32a453e6b859b698f4f7ad2ac65a25da16465eff6e896ed0d770a7b49c31',
        'config':
            '5c521c9e4b658b243fed24a553824e300703ab7b7bcc7d0db070d42867814bb3',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov6s6'
    },
    'yolov6s_mbla': {
        'source':
            '1d23b1e449eab4480a92be89fdb7a11e4237a8512620e1acf4f8d97dfd0d9026',
        'config':
            '28831baf848770245697ae72c9be39b76fbd7ed03fc0c042c011ffe46bf64693',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov6s_mbla'
    },
    'yolov6x_mbla': {
        'source':
            'cdc846ec680c4f48ec1fbacc533e6f72aa23550e285c24a635e1b9516dc9aeab',
        'config':
            '43422069de231060e9409de4b91cba57c0aecd28596fb177385003cfcce944af',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov6x_mbla'
    }
}

ANCHOR_PINS = {
    'yolov5m-obb-csl-dotav15': {
        'source':
            'fee4bf3bfa4a4c6187462ffa1a57e3d53f24fee2938c3b7e43bfe4e247a1147f',
        'config':
            '54d810b0fce80b5822de5dc77bf79652daff2afe8caa633eb3bb48ef29a88505',
        'converter':
            PINS['converter'],
        'config_name':
            'yolov5m_obb_csl_dotav15'
    },
    'yolov5m-obb-csl-dotav20': {
        'source':
            'c964985b56ab05bcb679718f3fe5261246fd41f8cf0e4e620ba5b1c68092a81a',
        'config':
            '6ebb78de7afcd1df642a2ae5b250e7026ec6db725f4b370946c85242ae7facb4',
        'converter':
            PINS['converter'],
        'config_name':
            'yolov5m_obb_csl_dotav20'
    },
    'yolov5n-obb-drone-vehicle': {
        'source':
            '1ce4cb3991d016843c05c22220c7f30c300fb08e6c55777c1bf18257eef7bef6',
        'config':
            'f73d63c02c07ba34e5d8c36925ba919fa63948177962d1572e64545429c59f62',
        'converter':
            PINS['converter'],
        'config_name':
            'yolov5n_obb_drone_vehicle'
    },
    'yolov5s-obb-csl-dotav10': {
        'source':
            '953114150b83c06fbc9e61d55a238fe357f5bb41229ec006e5dc2f8afd0bda4d',
        'config':
            '69b3026a62fb9a1b9e8d37092bd1cb684c196adbe3542a94b058fbbb943bef82',
        'converter':
            PINS['converter'],
        'config_name':
            'yolov5s_obb_csl_dotav10'
    },
    'yolov5s-seg': {
        'source':
            'dd0c2a7f06ad029008017451ab6c9946063ab65fceae2bc58d1089fa056ce734',
        'config':
            '149d1fe16b060083821b8acd3c06ed285de8f7bec0d216bcd89952775b9b8db1',
        'converter':
            PINS['converter'],
        'config_name':
            'yolov5s_seg'
    },
    'yolov7': {
        'source':
            '12edf3fc5aaaf93ac8b604f59fb340dbe234c9c4149c0ec2a6a26557504ff345',
        'config':
            'd74cc7b248d52eb3cdb7f71845c4b568eb3ff58af0836c3b228356c9a7975f3a',
        'converter':
            PINS['converter'],
        'config_name':
            'yolov7'
    },
    'yolov5n': {
        'source':
            '1cad0ece41bc351e2e1a3bd9b244dc4219f1b7b4d322928f13b6e7d19a00ef9d',
        'config':
            '0b916ed2b44e05c31a96ec0b2274e5118ad1061989b54b3caf7459db82095b9f',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov5n'
    },
    'yolov5s': {
        'source':
            '8924d3e7ad629fe01ba11bd52f5388619b2c60f4fd16c9fc8ec6061f9f662d68',
        'config':
            '0eb49ccdbdddfdb0a672c3e511925065bb7ba25e53610be9b94ab450ab4c0e6a',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov5s'
    },
    'yolov5m': {
        'source':
            'dc911e1c45d916deb6eff38c16cd1b7f34acb2f79393cdb97fef285745938799',
        'config':
            '2bca7d80f80bc8bcc0a938199a5dadf52c72040a701cba38588740de04031d57',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov5m'
    },
    'yolov5l': {
        'source':
            '79400551ff90a6c309b1c39ddff7e45665812fbb45b402a6a3986cb08f6de856',
        'config':
            'a24784db8ba9a7f4ffb9dd501eccafaef88631fd2499c03f5771c8c43fa9e37f',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov5l'
    },
    'yolov5x': {
        'source':
            'e48108e7a58e0627f5f9bfde608f478a92c7867e55e7068eff8637c780cabebd',
        'config':
            'ebf7020a441418725ddb0c3195d7a97ed0ef7c5e6ecefe7dfcb2c56c1913a8b6',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov5x'
    }
}

YOLOV8_PINS = {
    'yolov8s-cls': {
        'source':
            'b492ea0cb26df2f5a122c52db9518c73a197510672ebe738c69b3f45f038c6c6',
        'checkpoint':
            '8079e739ded3ce0837ceaade760d6d17d496f38aaa4ed73c3da5b91ee5a9ca3c',
        'config':
            '08e58d5d4d96d160393d4e28bfbc0ddf96c6342236138cf1db938ccca518f9b4',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8n-pose': {
        'source':
            '464d1265d08d157a6eff1e667eda343649df8aebc8b892b637f6f3744114db16',
        'checkpoint':
            'c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212',
        'config':
            '599e9415490ace87cfa632827bc9378bc67a4741a46d9446f46478c1f1ef291a',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8s-obb': {
        'source':
            'f9e512d2bb135e37af876d535d32b5487d7738497dbd8795cebe7b35a8a0117f',
        'checkpoint':
            '9e2827cf8a8182c1f68f7e01f5f6ce8601b7c92f497ede923ffbb567e772b819',
        'config':
            '6c92326ef710a205d9a0a34fc39f29678775ef68c1fd84a744287e1d23f09754',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8n-oiv7': {
        'source':
            '73c1d27ff67f964b2c43965943fcaa608a09c29a9ea90ff4ef59779c12222870',
        'checkpoint':
            '3851dfbf39ed2a076b1f39215cc22dba64eb5646f282bf964703785b0bed6a41',
        'config':
            '65666feef65be58870af7858af792da5bdf5fa990b07df9f1935291f9fc7399b',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8s-oiv7': {
        'source':
            '4125eb30fb6f276d25d293828da3561bc1468b05915762266b1f2f5bfa549321',
        'checkpoint':
            '4663086e1b8edbc4202a9ec589b03195ed149ef8aa8beeb4b503e0e35ff1731a',
        'config':
            '60c7e9cc135043d17f36555c1d2deb2c53e39c94b734e375bcd275cb6f554bbe',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8m-oiv7': {
        'source':
            '04e74e1235098c7cfa1f5af82f7dd903d7a1bf8907b5ce483ace34f7a3be110c',
        'checkpoint':
            '21ffa3718c577ac23e708e4c0544c49a20682efa03914d5f816166b54e8fd3fe',
        'config':
            '12f440f0a218c73f1becf90e9b848eb5c76860831e1af7e03cf043414b5c7e06',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8l-oiv7': {
        'source':
            '276121aca4b023874ec2803734ad00e3dec6fdd801e9d745911f2f7e031ff406',
        'checkpoint':
            '7cb0716bb760110d75c04586760084d616555c452c9ace7ed4b44980e8762236',
        'config':
            'c5d2421a2041b0404a76bf0177be71f500edbf404508f691a1e1265d4b69e7ea',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8x-oiv7': {
        'source':
            'b5db27f92ec34dae07f96c062ee09ac1a92b1b222a9484d37e6602866c105c80',
        'checkpoint':
            '89acc72b5b4d765a06dcb86c6b34a8b965e63b97c50b04d43fb8634dd27cee5a',
        'config':
            '12e12adb5d0825a28b0172dcad4a31286f4e3137427380bec51c5ec10f962066',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8x6-oiv7': {
        'source':
            'd599395d59275671c15267ffb4b14393e2f8463b7ecbef98b5433e9519757139',
        'checkpoint':
            'e3b97137551c59b3088205c6ffe4ef37c2ec67f19e4fd257d4c4633dc5693c63',
        'config':
            '403b89faffef52a81fd0895b4707697de4755ac0d27b9497013536392017a341',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8x-pose-p6': {
        'source':
            '18999ce4d367da62796d8dbf50e1c98e3e6dd624f473a89538d6c294faaea4b0',
        'checkpoint':
            '319004a4a2fe2da6734f881fe628f5825e5864f59a990e0faa90f7cbe30f4842',
        'config':
            'cfa7d0cb10aba2ce467e5a2af638e47d7d4947217cbb3c91ca0e1fd2251e28b7',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    }
}

WORLD_PINS = {
    'yolov8s-worldv2': {
        'source':
            '5e9dc432a92ea0ab823fc9d22f67b6468b93f9a7e48801158389d61451282d5d',
        'checkpoint':
            '9b2c17ab6124a913e9b3a5c170617920d91b0f01111a8479da69f00e2cf27792',
        'config':
            '5619065135e454fceceafcc8ea8a386209cacb6a914cea85d36052dc6d0f8ac7',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8m-worldv2': {
        'source':
            '57ef81410f1cdfb3510183f1d1cb97748d02d7b04590c1bebe8b207b49180260',
        'checkpoint':
            'b614d33aa35b8e61d988041ff6939dfb3ed627af88ccaf643e4cdb822eb41d71',
        'config':
            'fa58c19474b1fe0d1afc675c5e51a54b15dd0093d1f2c6c787ee4ee82d33f32a',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8l-worldv2': {
        'source':
            '24ff8aaa4959acfa381f43f6352d83ec92a86912252aaca9e5f509482197e806',
        'checkpoint':
            '276b618c2f04e6e08e32f085b3c0e8baf2dbffa46af5119b888423e859a6ee01',
        'config':
            '43ba6981de09eee91b75219e1a1b9460d25a818fdf012641ae940fc103999f27',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov8x-worldv2': {
        'source':
            'd484c8641295ccc82b970608f400174941f08a0eaa728fda2e6ebbaec098126d',
        'checkpoint':
            '41e771bfbbb8894dd857f3fef7cac3b3578dffd49fd3547101efa6a606a02a0e',
        'config':
            'fc185453918f068db92f4b4a39c0ee3409c71b7d46e634c6f018d5c2b6152ebd',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    }
}

YOLOV10_PINS = {
    'yolov10n': {
        'source':
            '1166b4a4e6083ca02ac2d777019ef51d8d4c91f2fbe8a625b50657b32d40caa8',
        'checkpoint':
            '11287ed0735678e7ba1ac2a9b3098c049155b3fde123992e724c1264bcc16b6f',
        'config':
            '53c78f3a8b0276e1312cc65e0ff0a64db34a39a495dc5ac0885f2b4f6fda9a11',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov10s': {
        'source':
            '6a9e8d0beac9bc6c052059865bc2f9ccd805483b866804fa6bfd6f3678855937',
        'checkpoint':
            '65fa8332c38a7189597a268897bce6c1026f9499711b9761fb0c2c639b91d4d6',
        'config':
            'd5e5b16f440110e4f30d3e1727ab16c1551f1c5f00eee9dbe43f6b33c3f4d62a',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov10m': {
        'source':
            '7daea29a7b9044fb2b82569361e2b1c92d09302d454bd242449c26b24fe1f6c6',
        'checkpoint':
            '6dc78f7a88591cec1e8716b8f5c7e3aefa9206684f025d202be34439ccb329a0',
        'config':
            'df2eca722efee9c0d3de78c40f026494df0e20f53083b4e132bd0e2c66283190',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov10b': {
        'source':
            '7cf9328caa92fe2469b8da8eae6ceaca65076a4098129b86548abb16b86e97d2',
        'checkpoint':
            '31ef0baecfa8010ebb4b53b0624836f30d73702b04710c23945782dba5d258c2',
        'config':
            '674d17afbaa64dcf22297aa1db9a4280ca0dd4b1c8c507cb49c832a2b92765fe',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov10l': {
        'source':
            'b55d41db8b96105ae33fdccaad58b6719fa768dc0b2861912b896a8e0bb89ad6',
        'checkpoint':
            'd0685e1e597f73aba8e56bc9651b6bb939c5b2f201dff5de0b9ef2a6207ae301',
        'config':
            'aa4b80ca0532343f1d43a85cbb97695c0336c7586ad85fb6ef8c40ca2f17231e',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolov10x': {
        'source':
            'ed34b77ec89045c9f79d4383c9468c249e92ca256edad9722ee3c410e3e13b92',
        'checkpoint':
            '605982e0b2c2ff070351afc8df3ecb38c54cfd7f133813acb366f454eb79b9a6',
        'config':
            'd07e6f7a3007dc99c3d2cad133e7385ba856f2f9a2a204a80f63ea3b1278b450',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    }
}

YOLOV9_PINS = {
    'yolov9c': {
        'source':
            'dd24fbf7ce5020b8dfd4e78c6e2670d040446c3b705a1a162f59555c519e839b',
        'config':
            '3bf512ae092e32970026fe90e2f1b56c53497a9558e40c695ca25a92fa1db3c0',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov9c'
    },
    'yolov9e': {
        'source':
            '49deba3efeafe13af67f608e06ddeadd54794ecbff7c7d633d70f74e7fafad39',
        'config':
            '596767b2c485f46e87f3c75fb1332a7d1d285bd172f35b6dcc0635d00500637d',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov9e'
    },
    'gelan-c': {
        'source':
            '1f229f7c65f47cf308ecbaf1190757a132939ab47ecbc1be85d33d9bcb2276cb',
        'config':
            '576d3d335e9a1eda9039af6402c8e8d70104f95f384167607a6502c1193d4cae',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov9_gelan_c'
    },
    'gelan-e': {
        'source':
            '5dad3c106a2ad66b2501990315099c97811227e306e42be8615d83936061b340',
        'config':
            '2ab3ea17ccf0a60d0c0466f73d967839729257dc0c4940e4f89ce79acc6fc1de',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9',
        'config_name':
            'yolov9_gelan_e'
    }
}

YOLO12_PINS = {
    'yolo12n': {
        'source':
            '0e09d894d4f6b576f619507c825e289197eaf60bea7637eb68d8bdb89867b536',
        'checkpoint':
            '419ff3dca37d69bacc93a50fa0c186a1c6f9fe62fae0f108b0872829689e9ca6',
        'config':
            'f946476ff6adfb91ae6225e7a96bdcc6c5bd67482296386efed1d9374c63d1c8',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolo12s': {
        'source':
            '327a0ab0c05fedeb44f0ce96e0efe60213b73cea74612396ca2c34a061f6658e',
        'checkpoint':
            'e915c2c4286e3f6f8610ef106fa3f94a7b8c19b30eccede5887e22c33ef75f58',
        'config':
            '60370afca2633df1914bd709e86c1982d4e0e953cd34a8d5cd1bab4f1ea502db',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolo12m': {
        'source':
            '8eaba8bac60425b87f60be455795b44e236fb3e4efcacec01cfd7ebf974c21d8',
        'checkpoint':
            '4c6d179786eddf6134ee469ae2f4ce04cbe4e9d1a47d6b669d9cd6b9c6c513d8',
        'config':
            'e92a66a8f6840f2010d1328e143695b586c68e7f5c3750a03087251c85ac91c9',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolo12l': {
        'source':
            '0bae4fb81631c862444e1915133250bb1b68bbd998f2a9e67cb66200e37984f7',
        'checkpoint':
            '0babd8dc8f775bb64bb052debdff3d8b9e9b57efa9d7bfa11c84bb82c3fec336',
        'config':
            'c4c05b650b9f5b7564013d9eab16658c6937e374dd5922d7ba9e2ba8e6e38e14',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'yolo12x': {
        'source':
            '8581362e9e7e4be8e0c1e08f674d9815a5c6147f529a3be9c2532232e6f59803',
        'checkpoint':
            '682ce8dadee004dbe964950f1bf3eda451671815a6ed62db80b398916b9b7c6f',
        'config':
            '420280232a75875dc731e6d85019a2e01ce96de1a3bbddf8f0795bfd8691c7d0',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    }
}

GOLD_PINS = {
    'gold_yolo_n': {
        'source':
            'fcd472a20583fd6e7593b8678111e348605749b6a92615223ea34944a027dbaf',
        'config':
            'c12cac1fb4d854992d42e6693cd99f8e773b76da85b3253153f046f542d83387',
        'config_name':
            'gold_yolo_n',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'gold_yolo_s': {
        'source':
            '9fdea713864d9663e18c9aa9fb06a6e9ec7dd73b91b6042b67d256b2b26805f4',
        'config':
            '9d77ed03671c858173b996b4e8f95a5e53b42fe49f7da84d6a3ce6aedd67359d',
        'config_name':
            'gold_yolo_s',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'gold_yolo_m': {
        'source':
            '07fdd50f44cb4fd660a702d1463ed4c8fe59c0a2d40cb8644334671218bdfcea',
        'config':
            '2c6b8b4a901093aae9b1afbd9d771ef4a40e850407715039b8e9fb2f37624533',
        'config_name':
            'gold_yolo_m',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    },
    'gold_yolo_l': {
        'source':
            'e5412c24e1813493d8eb8f34dc406e6c46735c5825480e327b10b1a1663f7b1e',
        'config':
            '4cb0bedaca291075dde0bf271d19768e383d663712871369327c580c6727b4cb',
        'config_name':
            'gold_yolo_l',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    }
}

DOCLAYOUT_PINS = {
    'doclayout_yolo': {
        'source':
            'f8ceeb5441efede2fe9a2ede2623d0e516c5295a38c01ffe3b4e170e403d320d',
        'config':
            '137b407b10ece2abc3b152aeffb18e1ea1f43c8a9a912662d8a9cb8724937db5',
        'config_name':
            'doclayout_yolo',
        'converter':
            '54c7394848bd68f54e2499d4e994f1bfb1cfbea9944ad74d090ac5d9c8a661d9'
    }
}


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def check_checkout(root, revision, consumed):
    command = ["git", "-C", str(root)]
    if subprocess.check_output(command + ["rev-parse", "HEAD"],
                               text=True).strip() != revision:
        raise ValueError(f"source revision mismatch: {root}")
    status = subprocess.check_output(
        command + ["status", "--porcelain", "--untracked-files=all", "--"] +
        consumed,
        text=True)
    changes = [
        line for line in status.splitlines()
        if "__pycache__/" not in line and not line.endswith((".pyc", ".pyo"))
    ]
    if changes:
        raise ValueError("modified conversion source: " + "; ".join(changes))


def replace_parameters(builder,
                       graph,
                       segment=False,
                       extra_head=False,
                       classify=False,
                       expected_groups=None,
                       known_parameters=None):
    import numpy as np
    from onnx import numpy_helper

    values = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    values[node.output[0]] = numpy_helper.to_array(attribute.t)
    for node in graph.node:
        if node.op_type == "Identity" and node.input[0] in values:
            values[node.output[0]] = values[node.input[0]]
    convolutions, fixed = {}, []
    for node in graph.node:
        if node.op_type not in ("Conv", "ConvTranspose", "Gemm"):
            continue
        weight = values[node.input[1]]
        bias = values[node.input[2]] if len(node.input) > 2 else None
        if (weight.shape == (1, 16, 1, 1) and bias is None and
                np.array_equal(weight.reshape(-1), np.arange(16))):
            fixed.append(node.name)
            continue
        if node.name in convolutions:
            raise ValueError(f"duplicate source convolution: {node.name}")
        convolutions[node.name] = (weight, bias)
    if (len(convolutions)
            != (expected_groups if expected_groups is not None else 40 if
                classify else 100 if segment else 96 if extra_head else 87) or
            len(fixed) != (0 if classify else 1) or
            sum(node.op_type == "ConvTranspose" for node in graph.node)
            != int(segment)):
        raise ValueError("pinned export convolution inventory differs")
    by_shape = {}
    for name, (weight, bias) in convolutions.items():
        by_shape.setdefault(weight.shape, []).append((name, weight, bias))
    used, rows, fixed_targets = set(), [], 0
    for index, op in enumerate(builder.ops):
        accounted = set((known_parameters or {}).get(index, []))
        for name, array in list(op.tensors.items()):
            if name in accounted:
                continue
            if name == "dfl_w":
                if not np.array_equal(array.reshape(-1), np.arange(16)):
                    raise ValueError("graph DFL projection differs")
                accounted.add(name)
                fixed_targets += 1
                continue
            if array.ndim not in (2, 4):
                continue
            bias_name = "b" if name == "w" else name[:-2] + "_b"
            bias = op.tensors.get(bias_name)
            matches = []
            # Unique content matching within shape buckets is quadratic in
            # convolution count; the pinned graphs have at most 100 groups.
            for source, weight, source_bias in by_shape.get(array.shape, []):
                if source in used or not np.allclose(
                        weight, array, rtol=1e-5, atol=1e-6):
                    continue
                if ((bias is None and source_bias is None) or
                    (bias is not None and source_bias is not None and
                     np.allclose(source_bias, bias, rtol=1e-5, atol=1e-6))):
                    matches.append((source, weight, source_bias))
            if len(matches) != 1:
                raise ValueError(
                    f"ambiguous/missing parameter: op.{index}.{name}")
            source, weight, source_bias = matches[0]
            used.add(source)
            op.tensors[name] = np.ascontiguousarray(weight)
            accounted.add(name)
            if source_bias is not None:
                op.tensors[bias_name] = np.ascontiguousarray(source_bias)
                accounted.add(bias_name)
            rows.append({
                "source": source,
                "target": f"op.{index}.{name}",
                "shape": list(weight.shape),
                "weight_sha256": hashlib.sha256(weight.tobytes()).hexdigest()
            })
        if accounted != set(op.tensors):
            raise ValueError(f"unaccounted graph parameters: op.{index}")
    if used != set(convolutions) or fixed_targets != (0 if classify else 1):
        raise ValueError(
            f"unconsumed source or graph parameters: missing={set(convolutions)-used}, unexpected={used-set(convolutions)}, fixed_targets={fixed_targets}"
        )
    return rows, fixed


def prepare_world_parameters(builder, model, graph):
    """Account for the official export's fixed-vocabulary attention/BN folds."""
    import numpy as np
    import torch
    import torch.nn.functional as functional
    from onnx import numpy_helper
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    values = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    consumers = {}
    for node in graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value":
                    values[node.output[0]] = numpy_helper.to_array(attribute.t)
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    def equal(a, b):
        return a.shape == b.shape and np.allclose(a, b, rtol=1e-5, atol=1e-6)

    def following(node, kind):
        nodes = consumers[node.output[0]]
        if len(nodes) != 1 or nodes[0].op_type != kind:
            raise ValueError("pinned World fold topology differs")
        return nodes[0]

    def constant(node):
        names = [name for name in node.input if name in values]
        if len(names) != 1:
            raise ValueError("pinned World fold constant differs")
        return names[0], values[names[0]]

    head = model.model[-1]
    folds, known = [], {}
    # Source ONNX folds each contrastive BatchNorm into the last image conv.
    # Fold the same three pairs before exact source convolution replacement.
    for level in range(3):
        conv = head.cv3[level][-1]
        original = conv.weight.detach().cpu().numpy()
        matches = [
            op for op in builder.ops if op.type == "conv" and
            "w" in op.tensors and np.array_equal(op.tensors["w"], original)
        ]
        if len(matches) != 1:
            raise ValueError("ambiguous World contrastive image convolution")
        fused = fuse_conv_bn_eval(conv, head.cv4[level].norm)
        matches[0].tensors["w"] = fused.weight.detach().cpu().numpy()
        matches[0].tensors["b"] = fused.bias.detach().cpu().numpy()

    guides = [
        n for n in graph.node if n.op_type == "Einsum" and
        n.input[1] in values and values[n.input[1]].ndim == 4
    ]
    attention = [layer.attn for layer in model.model if hasattr(layer, "attn")]
    ops = [(i, op)
           for i, op in enumerate(builder.ops)
           if op.type == "max_sigmoid_attn"]
    if len(guides) != len(attention) or len(guides) != len(ops) or len(
            guides) != 4:
        raise ValueError("pinned World attention inventory differs")
    for node, layer, (index, op) in zip(guides, attention, ops):
        with torch.no_grad():
            guide = layer.gl(model.txt_feats).reshape(1, 80, layer.nh,
                                                      layer.hc).numpy()
        name = node.input[1]
        if not equal(guide, values[name]):
            raise ValueError("World source attention guide differs")
        division = following(following(node, "ReduceMax"), "Div")
        _, divisor = constant(division)
        addition = following(division, "Add")
        bias_name, bias = constant(addition)
        expected_bias = layer.bias.detach().numpy().reshape(1, layer.nh, 1, 1)
        if not np.allclose(divisor, np.sqrt(layer.hc)) or not equal(
                expected_bias, bias):
            raise ValueError("World source attention scale/bias differs")
        if set(op.tensors) != {"gl_w", "gl_b", "bias"}:
            raise ValueError("unaccounted World attention parameter")
        known[index] = list(op.tensors)
        folds.append({
            "source_guide": name,
            "source_bias": bias_name,
            "target": f"op.{index}",
            "shape": list(guide.shape),
            "maximum_guide_error": float(np.max(np.abs(guide - values[name])))
        })

    heads = [
        n for n in graph.node if n.op_type == "Einsum" and
        n.input[1] in values and values[n.input[1]].ndim == 3
    ]
    targets = [
        (i, op) for i, op in enumerate(builder.ops) if op.type == "world_detect"
    ]
    if len(heads) != 3 or len(targets) != 1:
        raise ValueError("pinned World contrastive inventory differs")
    index, op = targets[0]
    normalized = functional.normalize(model.txt_feats, dim=-1).detach().numpy()
    allowed = {"dfl_w"}
    for level, node in enumerate(heads):
        if not equal(normalized, values[node.input[1]]):
            raise ValueError("World source fixed vocabulary differs")
        multiplication = following(node, "Mul")
        scale_name, scale = constant(multiplication)
        bias_name, bias = constant(following(multiplication, "Add"))
        cv4 = head.cv4[level]
        if not equal(cv4.logit_scale.exp().detach().numpy(),
                     scale) or not equal(cv4.bias.detach().numpy(), bias):
            raise ValueError("World source contrastive affine differs")
        prefix = f"cv4_{level}_"
        op.tensors[prefix + "logit_scale"] = np.asarray(
            scale, dtype=np.float32).reshape(1)
        op.tensors[prefix + "bias"] = np.asarray(bias,
                                                 dtype=np.float32).reshape(1)
        op.tensors[prefix + "bn_scale"] = np.ones_like(op.tensors[prefix +
                                                                  "bn_scale"])
        op.tensors[prefix + "bn_shift"] = np.zeros_like(op.tensors[prefix +
                                                                   "bn_shift"])
        allowed.update(
            prefix + k for k in ("logit_scale", "bias", "bn_scale", "bn_shift"))
        folds.append({
            "source_vocabulary": node.input[1],
            "source_scale": scale_name,
            "source_bias": bias_name,
            "target": f"op.{index}.cv4_{level}",
            "batch_norm_folded_into_source_convolution": True
        })
    if set(op.tensors) != allowed:
        raise ValueError("unaccounted World contrastive parameter")
    known[index] = sorted(allowed - {"dfl_w"})
    return known, folds


def area_source_parameters(model, graph):
    """Resolve exporter-renamed gamma through its owning cv2 residual path."""
    import numpy as np
    from onnx import numpy_helper

    values = {
        tensor.name: numpy_helper.to_array(tensor)
        for tensor in graph.initializer
    }
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    aliases = []
    for name, parameter in model.named_parameters():
        if not name.endswith(".gamma"):
            continue
        weight = name[:-len("gamma")] + "cv2.conv.weight"
        nodes = [
            node for node in graph.node
            if node.op_type == "Conv" and node.input[1] == weight
        ]
        if len(nodes) != 1:
            raise ValueError("area residual convolution is ambiguous: " + name)
        output = nodes[0].output[0]
        sigmoid = [
            node for node in consumers.get(output, [])
            if node.op_type == "Sigmoid"
        ]
        if len(sigmoid) != 1:
            raise ValueError("area residual sigmoid differs: " + name)
        silu = [
            node for node in consumers.get(output, [])
            if node.op_type == "Mul" and
            set(node.input) == {output, sigmoid[0].output[0]}
        ]
        if len(silu) != 1:
            raise ValueError("area residual activation differs: " + name)
        scale = [
            node for node in consumers.get(silu[0].output[0], [])
            if node.op_type == "Mul" and sum(
                value in values for value in node.input) == 1
        ]
        if len(scale) != 1:
            raise ValueError("area residual scale differs: " + name)
        additions = consumers.get(scale[0].output[0], [])
        if len(additions) != 1 or additions[0].op_type != "Add":
            raise ValueError("area residual addition differs: " + name)
        source = next(value for value in scale[0].input if value in values)
        value = values[source]
        if value.shape != (1, parameter.numel(), 1, 1):
            raise ValueError("area residual gamma shape differs: " + name)
        values[name] = np.ascontiguousarray(
            value.reshape(tuple(parameter.shape)))
        aliases.append(
            dict(source=source,
                 target=name,
                 sha256=hashlib.sha256(value.tobytes()).hexdigest()))
    return values, aliases


def build_graph(converter, model, extra_head):
    from torch import nn
    from ultralytics.nn.modules import C2PSA, SPPF, C2f, C3k2, Concat
    from ultralytics.nn.modules.block import C2, C2fAttn, ImagePoolingAttn, C2fCIB, SCDown, PSA, A2C2f, ABlock
    from ultralytics.nn.modules.head import OBB, Pose, Classify, Detect, Segment, WorldDetect

    class SourceGraphBuilder(converter.GraphBuilder):

        def emit_detect(self, head, inputs):
            if not isinstance(head, (Pose, OBB)):
                return super().emit_detect(head, inputs)
            if not extra_head or head.end2end:
                raise ValueError("pinned source pose/OBB head differs")
            features = []
            for i, src in enumerate(inputs):
                branches = [
                    self.emit_sequential(branch[i], src)
                    for branch in (head.cv2, head.cv3, head.cv4)
                ]
                features.append(self.add(converter.Op("concat", branches)))
            params = dict(reg_max=head.reg_max, nc=head.nc)
            params.update(
                dict(nk=head.nk, kpt_ndim=head.kpt_shape[1], kpt_scale=2)
                if isinstance(head, Pose) else dict(ne=head.ne, angle_logits=1))
            params.update(end2end=0, max_det=getattr(head, "max_det", 300))
            op = converter.Op("pose" if isinstance(head, Pose) else "obb",
                              features, **params)
            op.tensors["dfl_w"] = head.dfl.conv.weight.detach().cpu().float(
            ).numpy()
            return self.add(op)

        def emit_c2f_like(self, layer, src):
            if not isinstance(layer, C2fCIB):
                return super().emit_c2f_like(layer, src)
            h = self.emit_conv_module(layer.cv1, src)
            a = self.add(converter.Op("slice", [h], start=0, end=layer.c))
            b = self.add(
                converter.Op("slice", [h], start=layer.c, end=2 * layer.c))
            parts = [a, b]
            for block in layer.m:
                cur = self.emit_sequential(block.cv1, b)
                b = self.add(converter.Op("add",
                                          [b, cur])) if block.add else cur
                parts.append(b)
            return self.emit_conv_module(
                layer.cv2, self.add(converter.Op("concat", parts)))

        def emit_area_attention(self, layer, src):
            op = converter.Op('psa_attention', [src],
                              nh=layer.num_heads,
                              kd=layer.head_dim,
                              hd=layer.head_dim,
                              scale=layer.head_dim**-0.5,
                              area=layer.area,
                              pe_k=7)
            for tag in ('qkv', 'proj', 'pe'):
                conv = getattr(layer, tag).conv
                op.tensors[tag +
                           '_w'] = conv.weight.detach().cpu().float().numpy()
                if conv.bias is not None:
                    op.tensors[tag +
                               '_b'] = conv.bias.detach().cpu().float().numpy()
            return self.add(op)

        def emit_a2c2f(self, layer, src):
            parts = [self.emit_conv_module(layer.cv1, src)]
            for block in layer.m:
                cur = parts[-1]
                if isinstance(block, nn.Sequential):
                    for unit in block:
                        if not isinstance(unit, ABlock):
                            raise TypeError('unexpected area-attention block')
                        cur = self.add(
                            converter.Op(
                                'add',
                                [cur,
                                 self.emit_area_attention(unit.attn, cur)]))
                        cur = self.add(
                            converter.Op(
                                'add',
                                [cur, self.emit_sequential(unit.mlp, cur)]))
                else:
                    cur = self.emit_c3k(block, cur)
                parts.append(cur)
            out = self.emit_conv_module(layer.cv2,
                                        self.add(converter.Op('concat', parts)))
            if layer.gamma is not None:
                scale = converter.Op('channel_scale', [out])
                scale.tensors['scale'] = layer.gamma.detach().cpu().float(
                ).numpy()
                out = self.add(converter.Op('add', [src, self.add(scale)]))
            return out

        def build(self, network):
            # Source C2 retains only the final transformed half; C2f retains
            # every intermediate. Reuse the same native operators for both.
            outputs = []
            self.layers = []
            text_in = -1
            for i, layer in enumerate(network.model):
                f = layer.f
                src = -1 if i == 0 else (outputs[i - 1] if f == -1 else None
                                         if isinstance(f, list) else outputs[f])
                if isinstance(layer, WorldDetect):
                    idx = self.emit_world_detect(layer, [outputs[j] for j in f],
                                                 -1)
                elif isinstance(layer, Segment):
                    idx = self.emit_segment(layer, [outputs[j] for j in f])
                elif isinstance(layer, Classify):
                    idx = self.emit_classify(layer, src)
                elif isinstance(layer, Detect):
                    idx = self.emit_detect(layer, [outputs[j] for j in f])
                elif isinstance(layer, C2fAttn):
                    idx = self.emit_c2fattn(layer, src, text_in)
                elif isinstance(layer, ImagePoolingAttn):
                    idx = self.emit_image_pooling_attn(layer,
                                                       [outputs[j] for j in f],
                                                       text_in)
                    text_in = idx
                elif isinstance(layer, SCDown):
                    idx = self.emit_conv_module(
                        layer.cv2, self.emit_conv_module(layer.cv1, src))
                elif isinstance(layer, PSA):
                    h = self.emit_conv_module(layer.cv1, src)
                    a = self.add(
                        converter.Op("slice", [h], start=0, end=layer.c))
                    b = self.add(
                        converter.Op("slice", [h],
                                     start=layer.c,
                                     end=2 * layer.c))
                    b = self.add(
                        converter.Op("add",
                                     [b, self.emit_attention(layer.attn, b)]))
                    b = self.add(
                        converter.Op("add",
                                     [b, self.emit_sequential(layer.ffn, b)]))
                    idx = self.emit_conv_module(
                        layer.cv2, self.add(converter.Op("concat", [a, b])))
                elif isinstance(layer, A2C2f):
                    idx = self.emit_a2c2f(layer, src)
                elif isinstance(layer, C2PSA):
                    idx = self.emit_c2psa(layer, src)
                elif isinstance(layer, (C3k2, C2f)):
                    idx = self.emit_c2f_like(layer, src)
                elif isinstance(layer, C2):
                    h = self.emit_conv_module(layer.cv1, src)
                    c = layer.c
                    a = self.add(converter.Op("slice", [h], start=0, end=c))
                    b = self.add(converter.Op("slice", [h], start=c, end=2 * c))
                    for block in layer.m:
                        a = self.emit_bottleneck(block, a)
                    idx = self.emit_conv_module(
                        layer.cv2, self.add(converter.Op("concat", [a, b])))
                elif isinstance(layer, SPPF):
                    idx = self.emit_sppf(layer, src)
                elif isinstance(layer, nn.Upsample):
                    scale = layer.scale_factor
                    idx = self.add(
                        converter.Op("upsample", [src],
                                     sf=int(scale) if isinstance(
                                         scale,
                                         (int, float)) else int(scale[0])))
                elif isinstance(layer, Concat):
                    idx = self.add(
                        converter.Op("concat", [outputs[j] for j in f]))
                elif isinstance(layer, nn.Conv2d) or hasattr(layer, "conv"):
                    idx = self.emit_conv_module(layer, src)
                else:
                    raise TypeError(
                        f"unsupported pinned source layer {i}: {type(layer).__name__}"
                    )
                outputs.append(idx)
                self.layers.append({
                    "idx": i,
                    "type": type(layer).__name__,
                    "op": idx
                })

    builder = SourceGraphBuilder()
    builder.build(model)
    return builder


def build_selected_source_graph(converter,
                                source,
                                config_path,
                                threads,
                                anchor_based=False,
                                distance_based=False,
                                gold=False,
                                end2end=False,
                                hyper=False,
                                frozen_world=False):
    """Lower source predictions/prototypes; ONNX runs only during conversion."""
    import collections
    import tempfile
    import numpy as np
    import onnx
    import onnxruntime as ort
    import yaml

    config = yaml.safe_load(config_path.read_text())
    resnet = config["type"] == "yolov5_resnet"
    classify = config["type"] == "yolov5_cls" or resnet
    classes = config["cls_classes"] if resnet else config["classes"]
    segment = config["type"] == "yolov5_seg" or (hyper and
                                                 config["type"] == "yolov8_seg")
    face = config["type"] == "yolov6_face"
    csl = config["type"] == "yolov5_obb"
    if csl and not anchor_based:
        raise ValueError("CSL source requires its anchor head")
    if segment and not (anchor_based or hyper):
        raise ValueError("source segmentation requires the anchor head")
    nc = len(classes)
    original = onnx.load(source)
    model = onnx.ModelProto()
    model.CopyFrom(original)
    if gold:
        import onnxsim
        model, valid = onnxsim.simplify(model,
                                        check_n=0,
                                        perform_optimization=False)
        assert valid
        before = {
            t.name: onnx.numpy_helper.to_array(t)
            for t in original.graph.initializer
        }
        after = {
            t.name: onnx.numpy_helper.to_array(t)
            for t in model.graph.initializer
        }
        for name, value in before.items():
            if value.dtype.kind == 'f':
                assert name in after and np.array_equal(value,
                                                        after[name]), name
    input_dims = [
        d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim
    ]
    if len(input_dims) != 4:
        raise ValueError("source must have a four-dimensional RGB input")
    side = input_dims[2] or 640
    input_h, input_w = side, input_dims[3] or side
    if input_dims[0] not in (0,
                             1) or input_dims[1] != 3 or (not face and
                                                          input_w != input_h):
        raise ValueError("source must have a square RGB image input")
    if face and (input_h, input_w) not in ((192, 320), (320, 320)):
        raise ValueError("pinned face input dimensions differ")
    for dim, value in zip(model.graph.input[0].type.tensor_type.shape.dim,
                          [1, 3, input_h, input_w]):
        dim.ClearField("dim_param")
        dim.dim_value = value
    original_parents = {o: n for n in model.graph.node for o in n.output}
    ancestors, pending = set(), [model.graph.output[0].name]
    while pending:
        node = original_parents.get(pending.pop())
        if node is not None and node.name not in ancestors:
            ancestors.add(node.name)
            pending.extend(node.input)
    if classify:
        if (input_dims != [1, 3, 224, 224] or nc != 1000 or
                len(model.graph.output) != 1):
            raise ValueError("pinned classifier input/output contract differs")
        targets = [model.graph.output[0].name]
        dfl_nodes = []
    elif distance_based:
        import re
        source_weights = {
            t.name: onnx.numpy_helper.to_array(t)
            for t in original.graph.initializer
        }
        reg = sorted(
            (n for n in model.graph.node
             if n.op_type == "Conv" and re.fullmatch(
                 r"detect\.reg_preds(?:_lrtb)?\.[0-3]\.weight", n.input[1])),
            key=lambda n: n.input[1])
        cls = sorted(
            (n for n in model.graph.node if n.op_type == "Conv" and
             re.fullmatch(r"detect\.cls_preds\.[0-3]\.weight", n.input[1])),
            key=lambda n: n.input[1])
        if len(reg) not in (3, 4) or len(reg) != len(cls):
            raise ValueError("source distance/class prediction branches differ")
        if face:
            if nc != 1 or len(reg) != 4 or any(
                    source_weights[n.input[1]].shape[0] != 14
                    for n in reg) or any(
                        source_weights[n.input[1]].shape[0] != 1 for n in cls):
                raise ValueError(
                    "source face distance/landmark/class dimensions differ")
            distance_bins = 1
        else:
            distance_bins = {
                source_weights[n.input[1]].shape[0] // 4 for n in reg
            }
            if len(distance_bins) != 1 or any(
                    source_weights[n.input[1]].shape[0] % 4
                    for n in reg) or any(
                        source_weights[n.input[1]].shape[0] != 80 for n in cls):
                raise ValueError("source distance/class dimensions differ")
            distance_bins = distance_bins.pop()
        fixed_distance = {
            n.input[1]
            for n in model.graph.node
            if n.op_type == 'Conv' and n.input[1] == 'detect.proj_conv.weight'
        }
        if distance_bins > 1:
            if fixed_distance != {
                    'detect.proj_conv.weight'
            } or not np.array_equal(
                    source_weights['detect.proj_conv.weight'].reshape(-1),
                    np.arange(distance_bins, dtype=np.float32)):
                raise ValueError(
                    "source distance projection is not the exact fixed bin sequence"
                )
        elif fixed_distance:
            raise ValueError("unexpected source distance projection")
        targets = [n.output[0] for pair in zip(reg, cls) for n in pair]
        dfl_nodes = []
    elif anchor_based:
        import re
        head_nodes = sorted(
            (n for n in model.graph.node
             if n.name in ancestors and n.op_type == "Conv" and
             re.fullmatch(r"model\.\d+\.m\.[012]\.weight", n.input[1])),
            key=lambda n: n.input[1])
        if len(head_nodes) != 3:
            raise ValueError(
                "source must contain three anchor prediction convolutions")
        targets = [n.output[0] for n in head_nodes]
        if segment:
            if len(model.graph.output) != 2:
                raise ValueError(
                    "source segmentation must expose one prototype map")
            targets.append(model.graph.output[1].name)
        constants = {
            n.output[0]: onnx.numpy_helper.to_array(n.attribute[0].t)
            for n in model.graph.node
            if n.op_type == "Constant"
        }
        anchor_wh, anchor_constants = [], {}
        constants.update({
            t.name: onnx.numpy_helper.to_array(t)
            for t in model.graph.initializer
        })

        def follow(value, operation):
            matches = [
                n for n in model.graph.node if n.name in ancestors and
                n.op_type == operation and n.input[0] == value
            ]
            if len(matches) != 1:
                raise ValueError("source anchor decode has ambiguous consumers")
            return matches[0]

        for stride, head in zip([8, 16, 32], head_nodes):
            size = side // stride
            if config['type'] == 'yolov7':
                # This export folds (2 * sigmoid)^2 into sigmoid^2 and
                # 4 * anchors. Verify its complete decode before recovering
                # the existing native anchor-head metadata.
                reshape = follow(head.output[0], 'Reshape')
                transpose = follow(reshape.output[0], 'Transpose')
                sigmoid = follow(transpose.output[0], 'Sigmoid')
                split = follow(sigmoid.output[0], 'Split')
                power = follow(split.output[1], 'Pow')
                wh = follow(power.output[0], 'Mul')
                xy_scale = follow(split.output[0], 'Mul')
                xy = follow(xy_scale.output[0], 'Add')
                concat = follow(xy.output[0], 'Concat')
                attributes = lambda n: {
                    a.name: onnx.helper.get_attribute_value(a)
                    for a in n.attribute
                }
                grid = np.stack(np.meshgrid(np.arange(size), np.arange(size)),
                                axis=-1).astype(np.float32)[None, None]
                if (not np.array_equal(constants[reshape.input[1]],
                                       [1, 3, nc + 5, size, size]) or
                        attributes(transpose).get('perm') != [0, 1, 3, 4, 2] or
                        attributes(split) != {
                            'axis': 4,
                            'split': [2, 2, nc + 1]
                        } or constants[power.input[1]].size != 1 or
                        constants[power.input[1]].item() != 2 or
                        constants[xy_scale.input[1]].size != 1 or
                        constants[xy_scale.input[1]].item() != 2 * stride or
                        not np.array_equal(constants[xy.input[1]],
                                           (grid - .5) * stride) or
                        list(concat.input)
                        != [xy.output[0], wh.output[0], split.output[2]] or
                        attributes(concat).get('axis') != 4):
                    raise ValueError(
                        "source anchor decode differs from native arithmetic")
                name = wh.input[1]
                value = constants[name]
                if value.shape != (1, 3, 1, 1, 2):
                    raise ValueError("source folded anchor dimensions differ")
                values_wh = value[0, :, 0, 0].reshape(-1) / 4
            else:
                candidates = [(name, value) for name, value in constants.items(
                ) if value.shape == (1, 3, size, size, 2) and np.array_equal(
                    value, np.broadcast_to(value[:, :, :1, :1], value.shape))]
                if len(candidates) != 1:
                    raise ValueError("source anchor sizes are ambiguous")
                name, value = candidates[0]
                values_wh = value[0, :, 0, 0].reshape(-1)
            if np.any(values_wh <= 0) or not np.array_equal(
                    values_wh, values_wh.astype(np.uint32)):
                raise ValueError(
                    "source anchors must be positive integer pixel sizes")
            anchor_wh.extend(values_wh.astype(np.uint32).tolist())
            anchor_constants[name] = hashlib.sha256(value.tobytes()).hexdigest()
        dfl_nodes = []
    else:
        dfl_nodes = [
            n for n in model.graph.node if n.name in ancestors and
            n.op_type == "Conv" and n.input[1].endswith(".dfl.conv.weight")
        ]
        if len(dfl_nodes) != 1:
            raise ValueError("first source output must contain one DFL head")
        head_prefix = dfl_nodes[0].input[1].split(".dfl.")[0]
        targets = []
        for scale in range(3):
            parameters = [
                head_prefix + (".one2one_cv" if end2end else ".cv") +
                f"{branch}.{scale}.2.weight" for branch in [2, 3]
            ]
            matches = [
                n for n in model.graph.node if n.name in ancestors and
                n.op_type == "Concat" and len(n.input) == 2 and all(
                    name in original_parents for name in n.input) and [
                        original_parents[name].input[1]
                        if original_parents[name].op_type == "Conv" else None
                        for name in n.input
                    ] == parameters
            ]
            if frozen_world:
                matches = [
                    n for n in model.graph.node if n.name in ancestors and
                    n.op_type == 'Concat' and len(n.input) == 2 and all(
                        name in original_parents for name in n.input) and
                    original_parents[n.input[0]].op_type == 'Conv' and
                    original_parents[n.input[0]].input[1] == parameters[0] and
                    original_parents[n.input[1]].op_type == 'Add' and
                    head_prefix +
                    f'.cv4.{scale}.bias' in original_parents[n.input[1]].input
                ]
            if len(matches) != 1:
                raise ValueError(
                    "first source output must contain three raw box/class heads"
                )
            targets.append(matches[0].output[0])
            if segment:
                coefficients = [
                    n for n in model.graph.node
                    if n.op_type == "Conv" and n.input[1] == head_prefix +
                    f".cv4.{scale}.2.weight"
                ]
                if len(coefficients) != 1:
                    raise ValueError("source mask coefficient branch differs")
                targets.append(coefficients[0].output[0])
        if segment:
            if len(model.graph.output) != 2:
                raise ValueError("source mask prototype output differs")
            targets.append(model.graph.output[1].name)
    extracted = onnx.utils.Extractor(model).extract_model(
        [model.graph.input[0].name], targets)
    selected = {n.name for n in extracted.graph.node}
    parameter_ops = {"Conv", "ConvTranspose", "Gemm"}
    if hyper:
        parameter_ops.update(["MatMul", "BatchNormalization"])
    if frozen_world:
        parameter_ops.add('Einsum')
    initializers = {t.name for t in original.graph.initializer}
    parameter_nodes = {
        node.name: {name for name in node.input[1:] if name in initializers}
        for node in original.graph.node
        if node.op_type in parameter_ops
    }
    if hyper:
        # Linear biases in the pinned export are separate Add initializers.
        # Decoder constants are not learned parameters.
        for node in original.graph.node:
            if node.op_type == 'Add':
                biases = {
                    name for name in node.input
                    if name in initializers and name.endswith('.bias')
                }
                if biases:
                    parameter_nodes[node.name] = biases
    required = set().union(
        *(names for name, names in parameter_nodes.items() if name in selected))
    if anchor_based or distance_based or classify or hyper or frozen_world:
        all_learned = set().union(*parameter_nodes.values())
        if distance_based:
            all_learned -= fixed_distance
        if hyper or frozen_world:
            all_learned.remove(dfl_nodes[0].input[1])
        if required != all_learned:
            raise ValueError(
                "selected graph must consume every source parameter")
    if hyper or frozen_world:
        # The pinned exports already contain static constants. Preserve the
        # explicit hypergraph and BN arithmetic instead of refolding them.
        graph = extracted.graph
    else:
        with tempfile.TemporaryDirectory(prefix="yolo-source-") as folder:
            folder = Path(folder)
            before, after = folder / "selected.onnx", folder / "folded.onnx"
            onnx.save(extracted, before)
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            options.optimized_model_filepath = str(after)
            ort.InferenceSession(str(before),
                                 sess_options=options,
                                 providers=["CPUExecutionProvider"])
            graph = onnx.load(after).graph
    weights = {i.name: onnx.numpy_helper.to_array(i) for i in graph.initializer}
    source_weights = {
        i.name: onnx.numpy_helper.to_array(i) for i in original.graph.initializer
    }
    for name in required:
        if not np.array_equal(weights[name], source_weights[name]):
            raise ValueError("constant folding changed a learned parameter: " +
                             name)
    scalar_parameters = {
        name for name, value in source_weights.items()
        if gold and name.endswith('.alpha') and value.size == 1
    }
    if frozen_world:
        scalar_parameters = {
            name for node in graph.node if node.op_type in ('Add', 'Mul')
            for name in node.input
            if name in source_weights and source_weights[name].dtype.kind == 'f'
        }
        if len(scalar_parameters) != 10:
            raise ValueError('pinned frozen World scalar set differs')
    if gold:
        floating = {
            name for name, value in source_weights.items()
            if value.dtype.kind == 'f'
        }
        if floating != required | fixed_distance | scalar_parameters:
            raise ValueError('unaccounted Gold source parameter')
    identity_scalars = set()
    for name in scalar_parameters:
        if name in weights:
            if not np.array_equal(weights[name], source_weights[name]):
                raise ValueError('constant folding changed a learned gain: ' +
                                 name)
        else:
            aliases, pending, uses = {name}, [name], []
            while pending:
                alias = pending.pop()
                for node in original.graph.node:
                    if alias not in node.input:
                        continue
                    if node.op_type == 'Identity':
                        assert len(node.input) == len(node.output) == 1
                        for output in node.output:
                            if output not in aliases:
                                aliases.add(output)
                                pending.append(output)
                    else:
                        uses.append(node)
            if float(source_weights[name].reshape(-1)
                     [0]) != 1.0 or not uses or any(
                         node.op_type != 'Mul' or len(node.input) != 2
                         for node in uses):
                raise ValueError('nonidentity learned gain was removed: ' +
                                 name)
            identity_scalars.add(name)
    consumed_scalars = set()
    parents = {o: n for n in graph.node for o in n.output}
    users = collections.defaultdict(list)
    for node in graph.node:
        for name in node.input:
            users[name].append(node)
    builder = converter.GraphBuilder()
    values = {graph.input[0].name: -1}
    shapes = {graph.input[0].name: [1, 3, input_h, input_w]}
    consumed, activation_targets, rows = set(), {}, []

    def attr(node):
        return {
            a.name: onnx.helper.get_attribute_value(a) for a in node.attribute
        }

    def emit(node, kind, inputs, shape, **params):
        index = builder.add(converter.Op(kind, inputs, **params))
        values[node.output[0]] = index
        shapes[node.output[0]] = shape
        rows.append(dict(node=node.name, op=index, type=kind))
        return builder.ops[index]

    attention, fixed_attention, skip = {}, {}, set()
    if frozen_world:

        def following(node, kind):
            matches = users[node.output[0]]
            assert len(matches) == 1 and matches[0].op_type == kind
            return matches[0]

        equations = [n for n in graph.node if n.op_type == 'Einsum']
        guides = [
            n for n in equations if attr(n)['equation'] == b'bmchw,bnmc->bmhwn'
        ]
        assert len(equations) == 7 and len(guides) == 4
        for einsum in guides:
            reshape = parents[einsum.input[0]]
            assert reshape.op_type == 'Reshape'
            dimensions = weights[reshape.input[1]].tolist()
            assert len(dimensions) == 5 and dimensions[0] == 1
            _, nh, hc, height, width = dimensions
            guide = weights[einsum.input[1]]
            assert guide.shape == (1, nc, nh, hc)
            maximum = following(einsum, 'ReduceMax')
            assert attr(maximum) == dict(axes=[-1], keepdims=0)
            division = following(maximum, 'Div')
            divisor = weights[division.input[1]]
            assert divisor.size == 1 and float(divisor) > 0
            addition = following(division, 'Add')
            bias_name = next(n for n in addition.input if n in weights)
            assert weights[bias_name].shape == (1, nh, 1, 1)
            sigmoid = following(addition, 'Sigmoid')
            unsqueeze = following(sigmoid, 'Unsqueeze')
            assert weights[unsqueeze.input[1]].tolist() == [2]
            product = following(unsqueeze, 'Mul')
            projection = parents[next(
                n for n in product.input if n != unsqueeze.output[0])]
            assert projection.op_type == 'Reshape'
            assert weights[projection.input[1]].tolist() == [
                1, nh, -1, height, width
            ]
            restore = following(product, 'Reshape')
            restore_shape = weights[restore.input[1]].tolist()
            assert restore_shape in ([1, nh * hc, height,
                                      width], [1, -1, height, width])
            op = converter.Op('max_sigmoid_attn', [],
                              nh=nh,
                              hc=hc,
                              guide_divisor=float(divisor))
            op.tensors['guide'] = np.ascontiguousarray(
                guide.reshape(nc, nh * hc))
            op.tensors['bias'] = weights[bias_name].reshape(-1).copy()
            fixed_attention[restore.name] = (op, [
                reshape.input[0], projection.input[0]
            ], [1, nh * hc, height, width], einsum.input[1], bias_name)
            skip.update(n.name for n in [
                reshape, einsum, maximum, division, addition, sigmoid,
                unsqueeze, projection, product
            ])
    if hyper:
        nodes = [n for n in graph.node if n.name.startswith('/model.16/')]
        expected = [
            'Reshape', 'Transpose', 'Unsqueeze', 'Unsqueeze', 'Sub', 'Pow',
            'ReduceSum', 'Pow', 'Less', 'Cast', 'MatMul', 'Add', 'Transpose',
            'MatMul', 'ReduceSum', 'Reciprocal', 'Cast', 'IsInf', 'Where',
            'Mul', 'MatMul', 'ReduceSum', 'Reciprocal', 'Cast', 'IsInf',
            'Where', 'Mul', 'Add', 'Transpose', 'Reshape', 'BatchNormalization',
            'Sigmoid', 'Mul'
        ]
        if [n.op_type for n in nodes] != expected:
            raise ValueError('pinned hypergraph structure differs')
        reshape, fc, bias, bn = (nodes[i] for i in [0, 10, 11, 30])
        assert weights[reshape.input[1]].tolist() == [1, 256, -1]
        assert weights[nodes[29].input[1]].tolist() == [1, 256, 40, 40]
        assert float(weights[nodes[5].input[1]]) == 2.0
        assert weights[nodes[6].input[1]].tolist() == [-1]
        exponent = float(weights[nodes[7].input[1]].reshape(-1)[0])
        threshold = float(weights[nodes[8].input[1]])
        assert exponent == 0.4999997615814209 and threshold == 8.0
        assert attr(bn).get('training_mode', 0) == 0
        assert nodes[32].input[0] == nodes[30].output[0]
        assert list(nodes[31].input) == [nodes[30].output[0]]
        assert list(
            nodes[32].input) == [nodes[30].output[0], nodes[31].output[0]]
        op = converter.Op('hypergraph', [],
                          distance_power=exponent,
                          threshold=threshold,
                          epsilon=attr(bn)['epsilon'])
        fc_bias = next(n for n in bias.input if n in weights)
        assert weights[fc.input[1]].shape == (256, 256)
        op.tensors['fc_w'] = np.ascontiguousarray(weights[fc.input[1]].T)
        op.tensors['fc_b'] = weights[fc_bias].copy()
        for suffix, name in zip(['w', 'b', 'mean', 'var'], bn.input[1:]):
            assert weights[name].shape == (256,)
            op.tensors['bn_' + suffix] = weights[name].copy()
        parameters = [fc.input[1], fc_bias, *bn.input[1:]]
        attention[reshape.name] = (op, reshape.input[0], nodes[-1].output[0],
                                   parameters)
        skip.update(n.name for n in nodes[1:])
    if end2end:
        # A standard QKV attention block is one existing GGML PSA operator.
        graph_shapes = {
            v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
            for v in onnx.shape_inference.infer_shapes(
                onnx.helper.make_model(
                    graph, opset_imports=list(
                        model.opset_import))).graph.value_info
        }
        for softmax in graph.node:
            if softmax.op_type != 'Softmax':
                continue
            score_scale = parents[softmax.input[0]]
            assert score_scale.op_type == 'Mul'
            product = next(
                parents[n] for n in score_scale.input if n in parents)
            scale_name = next(n for n in score_scale.input if n in weights)
            scale = float(weights[scale_name].reshape(-1)[0])
            assert product.op_type == 'MatMul'
            qt = parents[product.input[0]]
            split = parents[product.input[1]]
            assert qt.op_type == 'Transpose' and split.op_type == 'Split'
            assert qt.input[0] == split.output[0] and product.input[
                1] == split.output[1]
            qr = parents[split.input[0]]
            qc = parents[qr.input[0]]
            assert qr.op_type == 'Reshape' and qc.op_type == 'Conv'
            shape_q = graph_shapes[qr.output[0]]
            split_dims = weights[split.input[1]].reshape(-1).tolist()
            assert attr(split)['axis'] == 2 and len(
                split_dims) == 3 and split_dims[0] == split_dims[1]
            nh, kd, hd = shape_q[1], split_dims[0], split_dims[2]
            assert shape_q[0] == 1 and shape_q[2] == 2 * kd + hd
            assert abs(scale - kd**-.5) < 1e-7
            prefix = qc.input[1].split('.qkv.')[0]
            projections = [
                n for n in graph.node
                if n.op_type == 'Conv' and n.input[1] == prefix +
                '.proj.conv.weight'
            ]
            positions = [
                n for n in graph.node
                if n.op_type == 'Conv' and n.input[1] == prefix +
                '.pe.conv.weight'
            ]
            assert len(projections) == len(positions) == 1
            proj, pe = projections[0], positions[0]
            add = parents[proj.input[0]]
            assert add.op_type == 'Add' and pe.output[0] in add.input
            output_r = parents[next(n for n in add.input if n != pe.output[0])]
            output_product = parents[output_r.input[0]]
            assert output_r.op_type == 'Reshape' and output_product.op_type == 'MatMul'
            vt = parents[output_product.input[1]]
            assert output_product.input[0] == split.output[2]
            assert vt.op_type == 'Transpose' and vt.input[0] == softmax.output[0]
            vr = parents[pe.input[0]]
            assert vr.op_type == 'Reshape' and vr.input[0] == split.output[2]
            op = converter.Op('psa_attention', [],
                              nh=nh,
                              kd=kd,
                              hd=hd,
                              scale=scale,
                              area=1)
            parameters = []
            for tag, n in [('qkv', qc), ('pe', pe), ('proj', proj)]:
                assert len(n.input) == 3
                for suffix, name in zip(['w', 'b'], n.input[1:]):
                    op.tensors[tag + '_' + suffix] = weights[name].copy()
                    parameters.append(name)
            selected_nodes = [
                qc, qr, split, qt, product, score_scale, softmax, vt,
                output_product, output_r, vr, pe, add, proj
            ]
            attention[qc.name] = (op, qc.input[0], proj.output[0], parameters)
            skip.update(n.name for n in selected_nodes if n.name != qc.name)
        assert len(attention) == 1
    if gold:
        graph_shapes = {
            v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
            for v in onnx.shape_inference.infer_shapes(
                onnx.helper.make_model(
                    graph, opset_imports=list(
                        model.opset_import))).graph.value_info
        }
        for softmax in graph.node:
            if softmax.op_type != 'Softmax':
                continue
            product = parents[softmax.input[0]]
            assert product.op_type == 'MatMul'
            qt = parents[product.input[0]]
            qr, kr = parents[qt.input[0]], parents[product.input[1]]
            qc, kc = parents[qr.input[0]], parents[kr.input[0]]
            output_product = users[softmax.output[0]][0]
            vt = parents[output_product.input[1]]
            vr = parents[vt.input[0]]
            vc = parents[vr.input[0]]
            output_t = users[output_product.output[0]][0]
            output_r = users[output_t.output[0]][0]
            assert all(n.op_type == 'Conv' for n in [qc, kc, vc])
            assert qc.input[0] == kc.input[0] == vc.input[0]
            assert all(n.op_type == 'Reshape' for n in [qr, kr, vr, output_r])
            assert all(
                n.op_type == 'Transpose' and attr(n)['perm'] == [0, 1, 3, 2]
                for n in [qt, vt, output_t])
            shape_q, shape_v = graph_shapes[qr.output[0]], graph_shapes[
                vr.output[0]]
            assert shape_q[0] == shape_v[0] == 1 and shape_q[1] == shape_v[1]
            nh, kd, hd = shape_q[1], shape_q[2], shape_v[2]
            op = converter.Op('psa_attention', [],
                              nh=nh,
                              kd=kd,
                              hd=hd,
                              scale=1.0)
            for slot in [1, 2]:
                values_qkv = [
                    weights[n.input[slot]].reshape(
                        nh, dim, *weights[n.input[slot]].shape[1:])
                    for n, dim in zip([qc, kc, vc], [kd, kd, hd])
                ]
                packed = np.concatenate(values_qkv, axis=1)
                op.tensors['qkv_w' if slot ==
                           1 else 'qkv_b'] = np.ascontiguousarray(
                               packed.reshape(nh * (2 * kd + hd),
                                              *packed.shape[2:]))
            nodes = [
                qc, qr, qt, kc, kr, vc, vr, vt, product, softmax,
                output_product, output_t, output_r
            ]
            attention[qc.name] = (op, qc.input[0], output_r.output[0], [
                n.input[i] for n in [qc, kc, vc] for i in [1, 2]
            ])
            skip.update(n.name for n in nodes if n.name != qc.name)
        assert attention and len(attention) == sum(
            n.op_type == 'Softmax' for n in graph.node)
    for node in graph.node:
        if node.name in fixed_attention:
            op, input_names, shape, guide, bias = fixed_attention[node.name]
            op.inputs = [values[name] for name in input_names]
            assert all(shapes[name] == shape for name in input_names)
            index = builder.add(op)
            values[node.output[0]], shapes[node.output[0]] = index, shape
            consumed.add(guide)
            consumed_scalars.add(bias)
            rows.append(dict(node=node.name, op=index, type=op.type))
            continue
        if node.name in attention:
            op, input_name, output_name, parameters = attention[node.name]
            op.inputs = [values[input_name]]
            index = builder.add(op)
            values[output_name] = index
            shapes[output_name] = (list(shapes[input_name])
                                   if op.type == 'hypergraph' else
                                   graph_shapes[output_name])
            consumed.update(parameters)
            rows.append(dict(node=node.name, op=index, type=op.type))
            continue
        if node.name in skip:
            continue
        a = attr(node)
        ins = [values[n] for n in node.input if n in values]
        shape = next((list(shapes[n]) for n in node.input if n in shapes), None)
        if frozen_world and node.op_type == 'Einsum':
            assert a['equation'] == b'bchw,bkc->bkhw' and len(ins) == 1
            vocabulary = weights[node.input[1]]
            assert vocabulary.shape == (1, nc, 512) and shape[1] == 512
            output_shape = [shape[0], nc, *shape[2:]]
            op = emit(node,
                      'conv',
                      ins,
                      output_shape,
                      act='none',
                      s=[1, 1],
                      p=[0, 0],
                      d=[1, 1],
                      k=[1, 1],
                      g=1)
            op.tensors['w'] = np.ascontiguousarray(
                vocabulary.reshape(nc, 512, 1, 1))
            op.tensors['b'] = np.zeros(nc, dtype=np.float32)
            consumed.add(node.input[1])
        elif node.op_type == 'Conv':
            assert len(ins) == 1 and len(
                node.input) in (2, 3), (node.name, list(node.input), ins)
            w = weights[node.input[1]]
            b = weights[node.input[2]] if len(node.input) == 3 else np.zeros(
                w.shape[0], np.float32)
            s, p, d = a.get('strides',
                            [1, 1]), a.get('pads',
                                           [0] * 4), a.get('dilations', [1, 1])
            assert p[:2] == p[2:]
            groups = a.get('group', 1)
            assert shape[1] == w.shape[1] * groups and w.shape[0] % groups == 0
            output_shape = [
                shape[0], w.shape[0], *[(shape[j + 2] + 2 * p[j] - d[j] *
                                         (w.shape[j + 2] - 1) - 1) // s[j] + 1
                                        for j in range(2)]
            ]
            if groups == shape[1] == w.shape[0] and groups > 1:
                op = emit(node,
                          'dwconv',
                          ins,
                          output_shape,
                          act='none',
                          s=s,
                          p=p[:2],
                          d=d,
                          k=list(w.shape[2:]),
                          g=groups)
                op.tensors['w'], op.tensors['b'] = w.copy(), b.copy()
                consumed.update(node.input[1:])
                continue
            group_ops = []
            for group in range(groups):
                src = ins[0]
                if groups > 1:
                    src = builder.add(
                        converter.Op('slice', [src],
                                     start=group * w.shape[1],
                                     end=(group + 1) * w.shape[1]))
                op = converter.Op('conv', [src],
                                  act='none',
                                  s=s,
                                  p=p[:2],
                                  d=d,
                                  k=list(w.shape[2:]),
                                  g=1)
                lo, hi = group * (w.shape[0] //
                                  groups), (group + 1) * (w.shape[0] // groups)
                op.tensors.update(w=w[lo:hi].copy(), b=b[lo:hi].copy())
                group_ops.append(builder.add(op))
            index = group_ops[0] if groups == 1 else builder.add(
                converter.Op('concat', group_ops))
            values[node.output[0]], shapes[node.output[0]] = index, output_shape
            activation_targets[index] = group_ops
            rows.append(
                dict(node=node.name, op=index, type='conv', groups=groups))
            consumed.update(node.input[1:])
        elif node.op_type == 'GlobalAveragePool':
            assert len(ins) == 1 and len(shape) == 4
            emit(node, 'avgpool', ins, [shape[0], shape[1], 1, 1])
        elif node.op_type == 'HardSigmoid':
            assert len(ins) == 1 and len(shape) == 4
            alpha, beta = a.get('alpha', .2), a.get('beta', .5)
            assert np.isfinite(alpha) and np.isfinite(beta)
            emit(node, 'hard_sigmoid', ins, shape, alpha=alpha, beta=beta)
        elif node.op_type == 'Reshape':
            # Lower only the verified NCHW channel-shuffle triplet. Other
            # reshapes must retain their explicit source-specific lowering.
            assert len(ins) == 1 and len(shape) == 4
            dimensions = weights[node.input[1]].reshape(-1).tolist()
            assert len(dimensions) == 5 and dimensions[0] == shape[0]
            groups = dimensions[1]
            assert groups > 0 and shape[1] % groups == 0
            assert dimensions == [
                shape[0], groups, shape[1] // groups, *shape[2:]
            ]
            assert len(users[node.output[0]]) == 1
            transpose = users[node.output[0]][0]
            assert transpose.op_type == 'Transpose'
            assert attr(transpose).get('perm') == [0, 2, 1, 3, 4]
            assert len(users[transpose.output[0]]) == 1
            restore = users[transpose.output[0]][0]
            assert restore.op_type == 'Reshape'
            restored = weights[restore.input[1]].reshape(-1).tolist()
            assert restored in (shape, [shape[0], -1, *shape[2:]])
            emit(node, 'channel_shuffle', ins, shape, groups=groups)
            values[restore.output[0]] = values[node.output[0]]
            shapes[restore.output[0]] = list(shape)
            skip.update([transpose.name, restore.name])
        elif node.op_type == 'Flatten':
            assert classify and a.get('axis', 1) == 1 and shape[2:] == [1, 1]
            values[node.output[0]], shapes[node.output[0]] = ins[0], shape[:2]
        elif node.op_type == 'Gemm':
            assert classify and len(ins) == 1 and len(node.input) == 3
            assert a.get('alpha', 1) == a.get('beta', 1) == 1
            assert a.get('transA', 0) == 0 and a.get('transB', 0) == 1
            w, b = (weights[name] for name in node.input[1:])
            assert shape == [1, w.shape[1]] and w.shape[0] == nc
            assert b.shape == (nc,)
            op = emit(node, 'linear', ins, [1, nc], out=nc)
            op.tensors.update(w=w.copy(), b=b.copy())
            consumed.update(node.input[1:])
        elif node.op_type == 'Relu':
            index = ins[0]
            assert len(users[node.input[0]]) == 1
            assert builder.ops[index].type in ('conv', 'add')
            for target in activation_targets.get(index, [index]):
                builder.ops[target].params['act'] = 'relu'
            values[node.output[0]], shapes[node.output[0]] = index, shape
        elif node.op_type == 'ConvTranspose':
            w = weights[node.input[1]]
            assert a.get('group',
                         1) == 1 and not any(a.get('pads', [0, 0, 0, 0]))
            assert not any(a.get('output_padding', [0, 0])) and a.get(
                'dilations', [1, 1]) == [1, 1]
            stride = a['strides']
            assert stride[0] == stride[1]
            assert w.ndim == 4 and w.shape[0] == shape[1]
            output_shape = [
                shape[0], w.shape[1],
                *[(shape[j + 2] - 1) * stride[j] + w.shape[j + 2]
                  for j in range(2)]
            ]
            op = converter.Op('conv_transpose', ins, s=stride[0])
            op.tensors['w'] = w.copy()
            if len(node.input) > 2:
                op.tensors['b'] = weights[node.input[2]].copy()
            index = builder.add(op)
            values[node.output[0]], shapes[node.output[0]] = index, output_shape
            consumed.update(node.input[1:])
            rows.append(dict(node=node.name, op=index, type='conv_transpose'))
        elif node.op_type == 'Sigmoid':
            sigmoid_users = users[node.output[0]]
            if not (len(sigmoid_users) == 1 and sigmoid_users[0].op_type
                    == 'Mul' and set(sigmoid_users[0].input)
                    == {node.input[0], node.output[0]}):
                emit(node, 'sigmoid', ins, shape)
                continue
            assert len(users[node.output[0]]) == 1
            mul = users[node.output[0]][0]
            assert mul.op_type == 'Mul' and set(
                mul.input) == {node.input[0], node.output[0]}, (node.name,
                                                                mul.op_type,
                                                                list(mul.input))
            index = values[node.input[0]]
            assert builder.ops[index].type in [
                'conv', 'dwconv', 'add', 'concat'
            ]
            assert {n.name for n in users[node.input[0]]
                   } == {node.name, mul.name}
            for target in activation_targets.get(index, [index]):
                builder.ops[target].params['act'] = 'silu'
            values[node.output[0]] = index
            shapes[node.output[0]] = shape
        elif node.op_type == 'Mul':
            if len(ins) == 1:
                constant = next(n for n in node.input if n in weights)
                assert weights[constant].size == 1
                emit(node,
                     'scale_bias',
                     ins,
                     shape,
                     gain=float(weights[constant].reshape(-1)[0]),
                     bias=0.0)
                if constant in scalar_parameters:
                    consumed_scalars.add(constant)
                continue
            if len(ins) == 2 and ins[0] != ins[1]:
                left, right = (shapes[name] for name in node.input)
                assert len(left) == len(right) == 4
                assert all(
                    x == y or x == 1 or y == 1 for x, y in zip(left, right))
                output_shape = [max(x, y) for x, y in zip(left, right)]
                # GGML broadcasts its second operand into the first; reject
                # two-sided expansion rather than silently changing shape.
                if right == output_shape and left != output_shape:
                    ins.reverse()
                assert left == output_shape or right == output_shape
                emit(node, 'mul', ins, output_shape)
                continue
            assert any(
                parents.get(n) is not None and parents[n].op_type == 'Sigmoid'
                for n in node.input)
            assert len(set(ins)) == 1
            values[node.output[0]] = ins[0]
            shapes[node.output[0]] = shape
        elif node.op_type in ['Add', 'Div'] and len(ins) == 1:
            constant = next(n for n in node.input if n in weights)
            assert weights[constant].size == 1
            scalar = float(weights[constant].reshape(-1)[0])
            assert node.op_type != 'Div' or node.input[1] == constant
            emit(node,
                 'scale_bias',
                 ins,
                 shape,
                 gain=1.0 / scalar if node.op_type == 'Div' else 1.0,
                 bias=scalar if node.op_type == 'Add' else 0.0)
            if constant in scalar_parameters:
                consumed_scalars.add(constant)
        elif node.op_type == 'Clip':
            lo, hi = [float(weights[n]) for n in node.input[1:]]
            assert lo == 0.0 and hi == 6.0
            emit(node, 'relu6', ins, shape)
        elif node.op_type == 'Add':
            assert len(ins) == 2 and all(
                shapes[n] == shape for n in node.input), (
                    node.name, list(node.input), ins,
                    [shapes.get(n) for n in node.input])
            emit(node, 'add', ins, shape)
        elif node.op_type in ['AveragePool', 'MaxPool']:
            k, s, p = a['kernel_shape'], a['strides'], a['pads']
            assert k[0] == k[1] and s[0] == s[1] and len(set(p)) == 1
            assert a.get('ceil_mode', 0) == 0 and a.get('count_include_pad',
                                                        1) == 1
            output_shape = [
                *shape[:2],
                *[(shape[j + 2] + 2 * p[j] - k[j]) // s[j] + 1 for j in range(2)
                 ]
            ]
            emit(node,
                 'avgpool' if node.op_type == 'AveragePool' else 'maxpool',
                 ins,
                 output_shape,
                 k=k[0],
                 s=s[0],
                 p=p[0])
        elif node.op_type == 'Slice':
            constants = [
                weights[n].reshape(-1).tolist() for n in node.input[1:]
            ]
            start, end = constants[:2]
            axes = constants[2] if len(constants) >= 3 else [0]
            steps = constants[3] if len(constants) >= 4 else [1]
            assert axes == [1] and steps == [1] and len(start) == len(end) == 1
            lo, hi = max(0, start[0]), min(shape[1], end[0])
            emit(node,
                 'slice',
                 ins, [shape[0], hi - lo, *shape[2:]],
                 start=lo,
                 end=hi)
        elif node.op_type == 'Split':
            split = a.get('split')
            if split is None:
                assert len(node.input) == 2 and node.input[1] in weights
                split = weights[node.input[1]].reshape(-1).tolist()
            assert a['axis'] == 1 and sum(split) == shape[1]
            start = 0
            for name, count in zip(node.output, split):
                values[name] = builder.add(
                    converter.Op('slice', ins, start=start, end=start + count))
                shapes[name] = [shape[0], count, *shape[2:]]
                start += count
        elif node.op_type == 'Unsqueeze':
            assert a['axes'] == [0] and len(shape) == 4
            values[node.output[0]] = [ins[0]]
            shapes[node.output[0]] = [1, *shape]
        elif node.op_type == 'Concat':
            if a['axis'] == 0:
                assert all(isinstance(v, list) for v in ins)
                values[node.output[0]] = sum(ins, [])
                shapes[node.output[0]] = [
                    len(values[node.output[0]]), *shape[1:]
                ]
            else:
                assert a['axis'] == 1 and len(shape) == 4
                assert all(
                    shapes[n][0] == shape[0] and shapes[n][2:] == shape[2:]
                    for n in node.input)
                emit(node, 'concat', ins, [
                    shape[0],
                    sum(shapes[n][1] for n in node.input), *shape[2:]
                ])
        elif node.op_type == 'ReduceSum':
            assert a['axes'] == [
                0
            ] and a['keepdims'] == 0 and len(ins) == 1 and isinstance(
                ins[0], list)
            inputs = ins[0]
            out = inputs[0]
            for other in inputs[1:]:
                out = builder.add(converter.Op('add', [out, other]))
            values[node.output[0]] = out
            shapes[node.output[0]] = shape[1:]
        elif node.op_type == 'Resize':
            linear = a['mode'] == b'linear'
            if linear:
                assert a[
                    'coordinate_transformation_mode'] == b'pytorch_half_pixel'
            else:
                assert a['mode'] == b'nearest' and a[
                    'coordinate_transformation_mode'] == b'asymmetric'
                assert a['nearest_mode'] == b'floor'
            if len(node.input) == 4 and node.input[3]:
                target = weights[node.input[3]].tolist()
            else:
                scales = weights[node.input[2]].tolist()
                assert len(scales) == 4 and scales[:2] == [1., 1.]
                assert all(
                    value >= 1 and int(value) == value for value in scales)
                target = [
                    int(value * factor) for value, factor in zip(shape, scales)
                ]
            assert target[:2] == shape[:2] and target[2] % shape[2] == target[
                3] % shape[3] == 0
            scale = target[2] // shape[2]
            assert scale == target[3] // shape[3]
            if scale == 1:
                # A source identity Resize carries no information or computation.
                values[node.output[0]], shapes[node.output[0]] = ins[0], target
            else:
                emit(node,
                     'interpolate' if linear else 'upsample',
                     ins,
                     target,
                     sf=scale,
                     align_corners=0)
        else:
            raise ValueError((node.name, node.op_type))
    if classify:
        assert len(
            graph.output) == 1 and shapes[graph.output[0].name] == [1, nc]
        head = converter.Op("classify", [values[graph.output[0].name]],
                            nc=nc,
                            crop_first=0 if resnet else 1)
        if resnet:
            head.params["preprocess"] = "resize_imagenet"
        dfl_name = None
    elif distance_based:
        heads = []
        for reg, cls in zip(graph.output[::2], graph.output[1::2]):
            assert shapes[reg.name][2:] == shapes[cls.name][2:]
            inputs = [values[reg.name], values[cls.name]]
            if face:
                # The source packs box distances then five xy landmarks;
                # the existing pose decoder expects distances, class, xy.
                inputs = [
                    builder.add(
                        converter.Op('slice', [values[reg.name]],
                                     start=0,
                                     end=4)),
                    values[cls.name],
                    builder.add(
                        converter.Op('slice', [values[reg.name]],
                                     start=4,
                                     end=14)),
                ]
            heads.append(builder.add(converter.Op('concat', inputs)))
        head = converter.Op('pose' if face else 'detect',
                            heads,
                            reg_max=distance_bins,
                            nc=nc,
                            end2end=int(end2end),
                            max_det=300)
        if face:
            head.params.update(nk=10, kpt_ndim=2, kpt_scale=1, max_det=1000)
        dfl_name = 'detect.proj_conv.weight' if distance_bins > 1 else None
        if dfl_name is not None:
            head.tensors['dfl_w'] = source_weights[dfl_name].copy()

    elif anchor_based:
        nm = shapes[graph.output[-1].name][1] if segment else 0
        predictions = graph.output[:-1] if segment else graph.output
        ne = 180 if csl else 0
        if any(shapes[o.name][1] != 3 * (5 + nc + nm + ne)
               for o in predictions):
            raise ValueError("source anchor prediction channels differ")
        head = converter.Op(
            "segment" if segment else "obb" if csl else "detect",
            [values[o.name] for o in graph.output],
            reg_max=1,
            nm=nm,
            nc=nc,
            end2end=int(end2end),
            max_det=3 * sum(
                (side // s)**2 for s in (8, 16, 32)) if csl else 300,
            anchors_per_cell=3,
            anchor_wh=anchor_wh)
        dfl_name = None
    else:
        if segment:
            heads = []
            for raw, coefficients in zip(graph.output[:-1:2],
                                         graph.output[1:-1:2]):
                assert shapes[raw.name][1] == 64 + nc
                assert shapes[raw.name][2:] == shapes[coefficients.name][2:]
                assert shapes[coefficients.name][1] == 32
                heads.append(
                    builder.add(
                        converter.Op(
                            'concat',
                            [values[raw.name], values[coefficients.name]])))
            assert len(heads) == 3
            nm = shapes[graph.output[-1].name][1]
            assert nm == 32
            inputs = heads + [values[graph.output[-1].name]]
        else:
            inputs = [values[o.name] for o in graph.output]
        head = converter.Op("segment" if segment else "detect",
                            inputs,
                            reg_max=16,
                            nc=nc,
                            end2end=int(end2end),
                            max_det=300)
        if segment:
            head.params['nm'] = nm
        dfl_name = dfl_nodes[0].input[1]
        head.tensors["dfl_w"] = source_weights[dfl_name].copy()
        if not np.array_equal(head.tensors["dfl_w"].reshape(-1),
                              np.arange(16, dtype=np.float32)):
            raise ValueError(
                "source DFL is not the fixed sixteen-bin projection")
    builder.add(head)
    if consumed != required:
        raise ValueError("selected source parameters are not fully consumed")
    if consumed_scalars | identity_scalars != scalar_parameters:
        raise ValueError('selected learned gains are not fully consumed')
    consumed |= consumed_scalars
    config = yaml.safe_load(config_path.read_text())
    metadata = dict(
        task="classify" if classify else "segment"
        if segment else "pose" if face else "obb" if csl else "detect",
        ne=180 if csl else 0,
        nm=nm if segment else 0,
        nc=nc,
        nl=1 if classify else len(heads) if distance_based else 3,
        imgsz=max(input_h, input_w),
        strides=[1.] if classify else
        [float(input_h // shapes[reg.name][2]) for reg in graph.output[::2]]
        if distance_based else [8., 16., 32.],
        names=classes
        if isinstance(classes, dict) else dict(enumerate(classes)))
    if face:
        keypoints = list(config["classes"].values())[0]
        if len(keypoints) != 5 or len(set(keypoints)) != 5:
            raise ValueError("source face keypoint schema differs")
        metadata.update(nk=10,
                        kpt_shape=[5, 2],
                        input_width=input_w,
                        input_height=input_h,
                        keypoint_names=keypoints)
    provenance = dict(
        source_output=original.graph.output[0].name,
        ignored_outputs=[]
        if segment else [o.name for o in original.graph.output[1:]],
        raw_heads=targets,
        selected_parameters=sorted(consumed),
        parameter_sha256={
            name: hashlib.sha256(source_weights[name].tobytes()).hexdigest()
            for name in sorted(consumed)
        },
        lossless_identity_scalars={
            name: hashlib.sha256(source_weights[name].tobytes()).hexdigest()
            for name in sorted(identity_scalars)
        },
        fixed_dfl=dfl_name,
        anchor_constants=anchor_constants if anchor_based else {},
        onnxruntime_version=ort.__version__)
    return builder, metadata, rows, dfl_name, provenance


ORIGINAL_YOLOE_PINS = {
    "yoloe-11s-seg":
        "8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3",
    "yoloe-11s-seg-pf":
        "22ed131030aaf1985d34f2ed58576c2fb7f30d5dbe0c435574a1c073c475920f",
    "yoloe-v8l-seg":
        "14e9c146f7f7efa0bfea8c5f82952c9f95fb1f9c3bf0f18b3727b76624f9d746",
    "yoloe-v8l-seg-pf":
        "a247e963341bafca421deae39a82f0a6627c3c7fac4564473b4e0149f65b2fd8",
}


def convert_original_yoloe(args):
    """Convert the original YOLOE topology, including the LRPC proposal gate."""
    import sys
    import gguf
    import numpy as np
    import torch
    from convert_yoloe_savpe_gguf import copy_gguf, extract_savpe_weights

    original = args.original_yoloe_source
    if original is None:
        raise ValueError(
            "original YOLOE conversion needs --original-yoloe-source")
    original = original.resolve()
    source_tree = hashlib.sha256()
    files = sorted((original / "ultralytics").rglob("*.py"))
    for path in files:
        source_tree.update((str(path.relative_to(original)) + "\0" +
                            sha256(path) + "\n").encode())
    if len(files) != 151 or source_tree.hexdigest(
    ) != "aab76308ad1b60a1fd80ff0453c39e816427a3c68b7cc86b87467ae4c6ed6844":
        raise ValueError("original YOLOE 40cd606c source tree differs")
    config = "anylabeling/configs/auto_labeling/" + (
        "yoloe_11s.yaml" if "11s" in args.variant else "yoloe_v8l.yaml")
    source_file = "anylabeling/services/auto_labeling/yoloe.py"
    check_checkout(args.upstream, SOURCE_REVISION, [source_file, config])
    expected_config = (
        "c8138a6d649377bf72c5ae8fbc2d925c0b661e026959d36661a813d3980d8d02"
        if "11s" in args.variant else
        "5493a4a7225dd5d3a147ac4d3cf6083c3c3af8e98024f3e43d567307518e69f3")
    if sha256(
            args.upstream / source_file
    ) != "5853134695947d16b5711eff04bfeda4605e8a426c9dc660e6dfe2e2cd68879e" or sha256(
            args.upstream / config) != expected_config:
        raise ValueError("frozen YOLOE wrapper/config differs")
    check_checkout(args.converter_source, CONVERTER_REVISION, [CONVERTER_FILE])
    converter_file = args.converter_source / CONVERTER_FILE
    if sha256(converter_file) != PINS["converter"] or sha256(
            args.source) != ORIGINAL_YOLOE_PINS[args.variant]:
        raise ValueError("pinned converter or YOLOE checkpoint differs")
    prompt_free = args.variant.endswith("-pf")
    if prompt_free and (
            args.checkpoint is None or sha256(args.checkpoint)
            != ORIGINAL_YOLOE_PINS[args.variant.removesuffix("-pf")]):
        raise ValueError("PF conversion needs the matching normal --checkpoint")

    # Import the pinned implementation before the modern serializer. Only the
    # serializer's primitive graph emitters are reused; no model forward runs.
    sys.path.insert(0, str(original))
    import ultralytics
    from ultralytics.nn.modules import C2PSA, SPPF, C2f, C3k2, Concat, Conv, DWConv
    from ultralytics.nn.modules.head import YOLOESegment
    if Path(ultralytics.__file__).resolve(
    ) != original / "ultralytics/__init__.py":
        raise ValueError("ultralytics was imported from another checkout")
    torch.set_num_threads(args.threads)

    def load(path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = checkpoint["model"].float().eval()
        if model.args.get("text_model") != "mobileclip:blt":
            raise ValueError("original MobileCLIP-B text contract differs")
        return model

    model = load(args.source)
    normal = load(args.checkpoint) if prompt_free else model
    head, vocabulary_head = model.model[-1], normal.model[-1]
    if not isinstance(head, YOLOESegment) or hasattr(
            head, "lrpc") or head.is_fused != prompt_free:
        raise ValueError("original unfused/PF head layout differs")
    head.end2end = vocabulary_head.end2end = False
    spec = importlib.util.spec_from_file_location("original_yoloe_serializer",
                                                  converter_file)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)

    class OriginalBuilder(converter.GraphBuilder):

        def retain_batch_norm(self, op, layer, tag=""):
            bn = getattr(layer, "bn", getattr(layer, "norm", None))
            if bn is None:
                return
            op.tensors[tag + "bn_eps"] = np.array([bn.eps], dtype=np.float32)
            for key, value in (("w", bn.weight), ("b", bn.bias),
                               ("mean", bn.running_mean), ("var",
                                                           bn.running_var)):
                op.tensors[tag + "bn_" + key] = np.ascontiguousarray(
                    value.detach().numpy(), dtype=np.float32)

        def emit_conv_module(self, layer, idx):
            result = super().emit_conv_module(layer, idx)
            self.retain_batch_norm(self.ops[result], layer)
            return result

        def emit_attention(self, layer, idx):
            result = super().emit_attention(layer, idx)
            for tag in ("qkv", "proj", "pe"):
                self.retain_batch_norm(self.ops[result], getattr(layer, tag),
                                       tag + "_")
            return result

        def emit_proto(self, proto, inputs):
            x = self.emit_conv_module(proto.cv1, inputs[0])
            x = self.emit_conv_transpose(proto.upsample, x)
            return self.emit_conv_module(proto.cv3,
                                         self.emit_conv_module(proto.cv2, x))

        def emit_world_detect(self, layer, inputs, text_in, op_type="world_detect"):
            result = super().emit_world_detect(layer, inputs, text_in, op_type)
            for i, contrastive in enumerate(layer.cv4):
                self.retain_batch_norm(self.ops[result], contrastive,
                                       f"cv4_{i}_")
            return result

        def emit_pf(self, layer, inputs):
            feats = []
            for i, src in enumerate(inputs):
                box = self.emit_sequential(layer.cv2[i], src)
                cls = self.emit_sequential(layer.cv3[i][:-1], src)
                proposal = self.emit_conv2d(layer.cv3[i][-1], cls)
                emb = self.emit_conv2d(vocabulary_head.cv3[i][-1], cls)
                mask = self.emit_sequential(layer.cv5[i], src)
                feats.extend([box, emb, mask, proposal])
            proto = self.emit_proto(layer.proto, inputs)
            idx = self.emit_world_detect(vocabulary_head, [],
                                         -1,
                                         op_type="world_segment")
            self.ops[idx].inputs = feats + [proto]
            self.ops[idx].params.update(nm=int(layer.nm),
                                        has_masks=1,
                                        proposal_filter=1)
            return idx

        def build(self, network):
            outputs = []
            self.layers = []
            for i, layer in enumerate(network.model):
                f = layer.f
                src = -1 if i == 0 else (outputs[-1] if f == -1 else None
                                         if isinstance(f, list) else outputs[f])
                if isinstance(layer, YOLOESegment):
                    inputs = [outputs[j] for j in f]
                    idx = self.emit_pf(
                        layer,
                        inputs) if prompt_free else self.emit_world_segment(
                            layer, inputs, -1)
                    ffn = vocabulary_head.reprta.m
                    for block in ("w12", "w3"):
                        for key in ("weight", "bias"):
                            value = getattr(getattr(ffn, block),
                                            key).detach().numpy()
                            self.ops[idx].tensors[
                                f"reprta_{block}_{key[0]}"] = np.ascontiguousarray(
                                    value)
                elif isinstance(layer, (C2f, C3k2)):
                    idx = self.emit_c2f_like(layer, src)
                elif isinstance(layer, C2PSA):
                    idx = self.emit_c2psa(layer, src)
                elif isinstance(layer, SPPF):
                    idx = self.emit_sppf(layer, src)
                elif isinstance(layer, torch.nn.Upsample):
                    if layer.mode != "nearest" or not isinstance(
                            layer.scale_factor, (float, int)):
                        raise ValueError(
                            "original nearest upsampling layout differs")
                    idx = self.add(
                        converter.Op("upsample", [src],
                                     sf=int(layer.scale_factor)))
                elif isinstance(layer, Concat):
                    idx = self.add(
                        converter.Op("concat", [outputs[j] for j in f]))
                elif isinstance(layer, (Conv, DWConv)):
                    idx = self.emit_conv_module(layer, src)
                else:
                    raise TypeError(
                        f"unsupported original layer {i}: {type(layer).__name__}"
                    )
                outputs.append(idx)
                self.layers.append(
                    dict(idx=i, type=type(layer).__name__, op=idx))

    builder = OriginalBuilder()
    builder.build(model)
    meta = dict(task="segment",
                nc=80,
                nm=int(head.nm),
                nl=int(head.nl),
                imgsz=640,
                strides=[float(x) for x in head.stride.tolist()],
                names=normal.names,
                world=1,
                text_model="mobileclip:blt")
    if len(normal.names) != 80 or meta["strides"] != [8., 16., 32.]:
        raise ValueError("original model class/stride layout differs")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / (args.variant + "-source-f32.gguf")
    receipt_path = args.output / (args.variant + "-conversion.json")
    if path.exists() or receipt_path.exists():
        raise ValueError(
            "output already exists; use a new conversion directory")
    converter.write_gguf(str(path), args.variant + "-source", builder, meta,
                         "f32")
    weights = {
        f"op.{i}.{key}": value.astype(np.float32)
        for i, op in enumerate(builder.ops)
        for key, value in op.tensors.items()
    }
    savpe = {} if prompt_free else extract_savpe_weights(head.savpe)
    reader = gguf.GGUFReader(str(path))
    temporary = path.with_suffix(".metadata.gguf")
    writer = gguf.GGUFWriter(str(temporary), "yolo")
    copy_gguf(reader, writer)
    writer.add_string("general.license", "agpl-3.0")
    writer.add_string("yolo.source_sha256", ORIGINAL_YOLOE_PINS[args.variant])
    writer.add_string("yolo.source_revision",
                      "40cd606cabdbe2b566d6f14a6b162c89206e9a1b")
    writer.add_string("yolo.wrapper_revision", SOURCE_REVISION)
    if prompt_free:
        writer.add_string("yolo.vocabulary_source_sha256",
                          sha256(args.checkpoint))
    else:
        writer.add_uint32("yolo.savpe", 1)
        for name, value in savpe.items():
            if value is None:
                raise ValueError("original SAVPE bias is missing: " + name)
            writer.add_tensor(name, np.ascontiguousarray(value,
                                                         dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    del reader
    temporary.replace(path)
    weights.update(savpe)
    reader = gguf.GGUFReader(str(path))
    if len(reader.tensors) != len(weights) or any(
            t.tensor_type != gguf.GGMLQuantizationType.F32 or
            not np.array_equal(t.data, weights[t.name])
            for t in reader.tensors):
        raise ValueError("original YOLOE F32 payload readback differs")
    receipt = dict(status="passed",
                   inference_acceptance=False,
                   forward_executed=False,
                   variant=args.variant,
                   source_sha256=sha256(args.source),
                   original_source_tree_sha256=source_tree.hexdigest(),
                   ultralytics_package=ultralytics.__file__,
                   converter_sha256=sha256(converter_file),
                   vocabulary_source_sha256=sha256(args.checkpoint)
                   if prompt_free else None,
                   output=str(path),
                   output_sha256=sha256(path),
                   proposal_filter=prompt_free,
                   batch_norm_folded_into_convolution=False,
                   savpe_tensors=len(savpe),
                   layers=builder.layers,
                   parameter_sha256={
                       key: hashlib.sha256(value.tobytes()).hexdigest()
                       for key, value in weights.items()
                   })
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")


def convert_mobileclip_b(args):
    """Serialize the original YOLOE text tower without changing its weights."""
    import gguf
    import numpy as np
    import open_clip
    import torch

    source_sha = "670844f7a886dd6eff7a9285adfc53f3d3c889c03bfc8354010cb5c6bf27441a"
    config = "anylabeling/configs/auto_labeling/yoloe_11s.yaml"
    check_checkout(args.upstream, SOURCE_REVISION, [config])
    if sha256(args.source) != source_sha:
        raise ValueError("pinned original MobileCLIP-B checkpoint differs")
    torch.set_num_threads(args.threads)
    state = torch.load(args.source, map_location="cpu", weights_only=True)
    source = {
        name.removeprefix("text_encoder."): value
        for name, value in state.items()
        if name.startswith("text_encoder.")
    }
    consumed, weights = set(), {}

    def take(name, target, shape, transpose=False):
        value = source[name]
        if tuple(value.shape) != shape or value.dtype != torch.float32:
            raise ValueError("pinned text tensor layout differs: " + name)
        consumed.add(name)
        array = value.numpy().reshape(shape)
        weights[target] = np.ascontiguousarray(array.T if transpose else array)

    take("embedding_layer.weight", "mobileclip.token_embedding.weight",
         (49408, 512))
    take("positional_embedding.pos_embed.pos_embed",
         "mobileclip.positional_embedding", (1, 1, 77, 512))
    weights["mobileclip.positional_embedding"] = weights[
        "mobileclip.positional_embedding"].reshape(77, 512)
    take("transformer.0.pre_norm_mha.0.weight", "mobileclip.ln_pre.weight",
         (512,))
    take("transformer.0.pre_norm_mha.0.bias", "mobileclip.ln_pre.bias", (512,))
    mapping = [("pre_norm_mha.1.qkv_proj", "attn.in_proj", 1536, 512),
               ("pre_norm_mha.1.out_proj", "attn.out_proj", 512, 512),
               ("pre_norm_ffn.0", "ln_mid", 512, None),
               ("pre_norm_ffn.1", "mlp.c_fc", 2048, 512),
               ("pre_norm_ffn.4", "mlp.c_proj", 512, 2048)]
    for i in range(12):
        prefix = f"mobileclip.blk{i}."
        for original, native, rows, cols in mapping:
            for suffix in ("weight", "bias"):
                separator = "_" if native == "attn.in_proj" else "."
                shape = (rows, cols) if suffix == "weight" and cols else (rows,)
                take(f"transformer.{i}.{original}.{suffix}",
                     prefix + native + separator + suffix, shape)
        next_norm = (f"transformer.{i + 1}.pre_norm_mha.0"
                     if i < 11 else "final_layer_norm")
        for suffix in ("weight", "bias"):
            take(next_norm + "." + suffix, prefix + "ln_post." + suffix, (512,))
    take("projection_layer",
         "mobileclip.text_projection", (512, 512),
         transpose=True)
    if consumed != set(source) or len(weights) != 149:
        raise ValueError("text parameter mapping is incomplete")

    tokenizer = open_clip.get_tokenizer("ViT-B-16")
    vocab = [None] * len(tokenizer.encoder)
    for token, index in tokenizer.encoder.items():
        vocab[index] = token
    merges = [
        " ".join(pair) for pair, _ in sorted(tokenizer.bpe_ranks.items(),
                                             key=lambda item: item[1])
    ]
    if len(vocab) != 49408 or not all(vocab) or len(merges) != 48894:
        raise ValueError("CLIP BPE vocabulary differs")
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "mobileclip-blt-source-f32.gguf"
    writer = gguf.GGUFWriter(str(path), "mobileclip")
    writer.add_string("general.name", "mobileclip-blt-source-f32")
    writer.add_string("general.license", "LicenseRef-Apple-ML-MobileCLIP")
    writer.add_string("yolo.task", "text")
    writer.add_string("mobileclip.target_space", "mobileclipb")
    writer.add_string("mobileclip.source_sha256", source_sha)
    writer.add_string("mobileclip.dtype", "f32")
    for key, value in dict(embed_dim=512,
                           n_layers=12,
                           n_heads=8,
                           text_ctx=77,
                           vocab_size=49408).items():
        writer.add_uint32("mobileclip." + key, value)
    writer.add_array("mobileclip.vocab", vocab)
    writer.add_array("mobileclip.merges", merges)
    for name, value in weights.items():
        writer.add_tensor(name, value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reader = gguf.GGUFReader(str(path))
    if len(reader.tensors) != len(weights) or any(
            tensor.tensor_type != gguf.GGMLQuantizationType.F32 or
            not np.array_equal(tensor.data, weights[tensor.name])
            for tensor in reader.tensors):
        raise ValueError("GGUF tensor payload differs from source")
    receipt = dict(status="passed",
                   inference_acceptance=False,
                   source_sha256=source_sha,
                   output=str(path),
                   output_sha256=sha256(path),
                   source_text_tensors=len(source),
                   output_tensors=len(weights),
                   target_space="mobileclipb",
                   parameter_sha256={
                       name: hashlib.sha256(value.tobytes()).hexdigest()
                       for name, value in weights.items()
                   })
    (args.output / "mobileclip-blt-conversion.json"
    ).write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",
                        type=Path,
                        help="Official pinned YOLO ONNX export")
    parser.add_argument(
        "output",
        type=Path,
        help="Directory for native GGUF conversions and receipt")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help=
        "Pinned YOLO topology checkpoint; unused for native exports or trained OBB YAML topology"
    )
    parser.add_argument("--upstream",
                        type=Path,
                        required=True,
                        help="Pinned X-AnyLabeling-GGML checkout")
    parser.add_argument("--converter-source",
                        type=Path,
                        required=True,
                        help="Pinned ultralytics-ggml checkout")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--original-yoloe-source",
                        type=Path,
                        help="Original YOLOE 40cd606c source archive checkout")
    parser.add_argument(
        "--variant",
        choices=("yolo11s", "yolo11s-seg", "yolo11s-pose", "yolo11s-obb",
                 "yolo11s-cls", *YOLOV8_PINS, *WORLD_PINS, *YOLOV10_PINS,
                 *YOLOV9_PINS, *ANCHOR_PINS, *YOLO12_PINS, *YOLOV6_PINS,
                 *GOLD_PINS, *DOCLAYOUT_PINS, *NATIVE_CLASSIFY_PINS,
                 *YOLOV6_FACE_PINS, *HYPER_PINS, *FROZEN_WORLD_PINS,
                 *TRAINED_OBB_PINS, "mobileclip-blt", *ORIGINAL_YOLOE_PINS),
        default="yolo11s")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    if args.variant == "mobileclip-blt":
        convert_mobileclip_b(args)
        return
    if args.variant in ORIGINAL_YOLOE_PINS:
        convert_original_yoloe(args)
        return
    anchor_based = args.variant in ANCHOR_PINS
    csl = anchor_based and '_obb_' in ANCHOR_PINS[args.variant]['config_name']
    doclayout = args.variant in DOCLAYOUT_PINS
    gold = args.variant in GOLD_PINS
    face = args.variant in YOLOV6_FACE_PINS
    distance_based = args.variant in YOLOV6_PINS or gold or face
    native_classify = args.variant in NATIVE_CLASSIFY_PINS
    hyper = args.variant in HYPER_PINS
    frozen_world = args.variant in FROZEN_WORLD_PINS
    native = args.variant in YOLOV9_PINS or anchor_based or distance_based or doclayout or native_classify or hyper or frozen_world
    world = args.variant in WORLD_PINS
    area = args.variant in YOLO12_PINS
    segment = args.variant == "yolo11s-seg"
    pose = "-pose" in args.variant
    trained_obb = args.variant in TRAINED_OBB_PINS
    obb = args.variant.endswith("-obb") or csl
    classify = args.variant.endswith("-cls")
    pins = CLASSIFY_PINS if classify else SEGMENT_PINS if segment else POSE_PINS if pose else OBB_PINS if obb else PINS
    pins = YOLOV10_PINS.get(
        args.variant,
        WORLD_PINS.get(args.variant, YOLOV8_PINS.get(args.variant, pins)))
    if native:
        pins = (FROZEN_WORLD_PINS if frozen_world else
                HYPER_PINS if hyper else NATIVE_CLASSIFY_PINS if native_classify
                else DOCLAYOUT_PINS if doclayout else GOLD_PINS if gold else
                YOLOV6_FACE_PINS if face else YOLOV6_PINS if distance_based else
                ANCHOR_PINS if anchor_based else YOLOV9_PINS)[args.variant]
    elif area:
        pins = YOLO12_PINS[args.variant]
    elif trained_obb:
        pins = TRAINED_OBB_PINS[args.variant]
    config_file = (
        "anylabeling/configs/auto_labeling/yolo11s_cls.yaml"
        if classify else "anylabeling/configs/auto_labeling/yolo11s_seg.yaml"
        if segment else "anylabeling/configs/auto_labeling/yolo11s_pose.yaml"
        if pose else "anylabeling/configs/auto_labeling/yolo11s_obb.yaml"
        if obb else CONFIG_FILE)
    if args.variant in YOLOV8_PINS or args.variant in YOLOV10_PINS or world or area:
        config_file = "anylabeling/configs/auto_labeling/" + args.variant.replace(
            "-", "_") + ".yaml"
    if native or trained_obb:
        config_file = "anylabeling/configs/auto_labeling/" + pins[
            "config_name"] + ".yaml"
    check_checkout(args.upstream, SOURCE_REVISION, [config_file])
    check_checkout(args.converter_source, CONVERTER_REVISION,
                   [CONVERTER_FILE, "ultralytics"])
    inputs = {
        "source": args.source,
        "checkpoint": args.checkpoint,
        "config": args.upstream / config_file,
        "converter": args.converter_source / CONVERTER_FILE
    }
    if native or trained_obb:
        del inputs["checkpoint"]
        if trained_obb:
            inputs["topology"] = args.converter_source / pins["topology_file"]
    elif args.checkpoint is None:
        parser.error("--checkpoint is required for topology conversion")
    for name, path in inputs.items():
        if sha256(path) != pins[name]:
            parser.error(f"pinned input differs: {path}")
    # Full Q8 and a final-convolution F16 recipe both change the source's
    # top label on Zidane. Register only independently qualified precisions.
    quantizations = (("f32",) if trained_obb or csl or hyper or frozen_world
                     else ("f32", "f16") if native_classify else
                     ("f32",) if doclayout else ("f32", "f16", "q8_0"))
    outputs = [
        args.output / f"{args.variant}-source-{q}.gguf" for q in quantizations
    ]
    if args.variant == "yolo11s-cls":
        outputs[-1] = args.output / (args.variant +
                                     "-source-attention-f16-q8_0.gguf")
    if args.variant == "yolo12n":
        outputs[1] = args.output / (args.variant +
                                    "-source-backbone-f32-f16.gguf")
        outputs[2] = args.output / (args.variant +
                                    "-source-backbone-f32-last-mlp-q8_0.gguf")
    elif args.variant == "yolo12s":
        outputs[2] = args.output / (args.variant + "-source-mlp-q8_0.gguf")
    elif args.variant == "yolo12x":
        outputs[1] = args.output / (args.variant +
                                    "-source-backbone-head-f32-f16.gguf")
    elif args.variant == "yolov5s":
        outputs[1] = args.output / (args.variant +
                                    "-source-backbone-f32-f16.gguf")
    elif args.variant == "gelan-c":
        outputs[2] = args.output / (args.variant +
                                    "-source-f16-feature-regression-q8_0.gguf")
    elif args.variant == "yolov7":
        outputs[2] = args.output / (args.variant +
                                    "-source-small-path-f16-q8_0.gguf")
    receipt = args.output / "conversion.json"
    if any(path.exists() for path in outputs + [receipt]):
        parser.error("output already exists; use a new conversion directory")
    spec = importlib.util.spec_from_file_location("yolo_converter",
                                                  inputs["converter"])
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    source_selection = None
    area_aliases = []
    if native:
        builder, metadata, rows, fixed, source_selection = build_selected_source_graph(
            converter,
            args.source,
            inputs["config"],
            args.threads,
            anchor_based,
            distance_based,
            gold,
            end2end=doclayout,
            hyper=hyper,
            frozen_world=frozen_world)
        folds = []
    else:
        import onnx
        import torch
        import ultralytics

        if not Path(ultralytics.__file__).resolve().is_relative_to(
                args.converter_source.resolve()):
            parser.error("Ultralytics was imported outside the pinned checkout")
        torch.set_num_threads(args.threads)
        if trained_obb:
            import yaml
            from ultralytics.nn.modules import SPPF
            from ultralytics.nn.tasks import OBBModel

            topology = yaml.safe_load(inputs["topology"].read_text())
            topology["scale"] = pins["scale"]
            classes = yaml.safe_load(inputs["config"].read_text())["classes"]
            if classes != ["car", "bus"]:
                raise ValueError("pinned trained OBB class order differs")
            model = OBBModel(topology, nc=len(classes), verbose=False)
            model = model.cpu().float().eval()
            model.names = dict(enumerate(classes))
            # These pinned exports activate cv1 before SPPF pooling. The
            # newer topology constructor disables that historical SiLU.
            for layer in model.modules():
                if isinstance(layer, SPPF):
                    layer.cv1.act = torch.nn.SiLU()
        else:
            model = converter.YOLO(str(
                args.checkpoint)).model.cpu().float().eval()
        model.fuse()
        graph = onnx.load(args.source).graph
        if args.variant in YOLOV8_PINS or area or trained_obb:
            # Old exports and newer topology checkpoints can carry different
            # training weights. Their exact named parameters identify the mapping.
            from onnx import numpy_helper
            values = {
                t.name: numpy_helper.to_array(t) for t in graph.initializer
            }
            if trained_obb:
                # Old exports share some learned biases through Identity.
                for node in graph.node:
                    if node.op_type == "Identity" and node.input[0] in values:
                        values[node.output[0]] = values[node.input[0]]
            if area:
                values, area_aliases = area_source_parameters(model, graph)
            parameters = dict(model.named_parameters())
            required = {
                name for node in graph.node
                if node.op_type in ("Conv", "ConvTranspose", "Gemm")
                for name in node.input[1:]
            }
            if area:
                required.update(row["target"] for row in area_aliases)
            if set(parameters) != required:
                raise ValueError("source and topology parameter names differ")
            with torch.no_grad():
                for name, parameter in parameters.items():
                    value = values[name]
                    if tuple(parameter.shape) != value.shape:
                        raise ValueError("source parameter shape differs: " +
                                         name)
                    parameter.copy_(torch.from_numpy(value.copy()))
        size = 224 if classify else 1024 if obb else 640
        if args.variant in YOLOV8_PINS or trained_obb:
            dimensions = [
                d.dim_value for d in graph.input[0].type.tensor_type.shape.dim
            ]
            if (len(dimensions) != 4 or dimensions[:2] != [1, 3] or
                    dimensions[2] <= 0 or dimensions[2] != dimensions[3]):
                raise ValueError(
                    "pinned source input must be a static square RGB image")
            size = dimensions[2]
        with torch.inference_mode():
            model(torch.zeros(1, 3, size, size))
        builder = build_graph(converter, model, pose or obb)
        if classify:
            if builder.ops[-1].type != "classify":
                raise ValueError("pinned classifier head differs")
            builder.ops[-1].params["crop_first"] = 1
        known, folds = prepare_world_parameters(builder, model,
                                                graph) if world else ({}, [])
        groups = (
            sum(n.op_type in ("Conv", "Gemm") for n in graph.node) -
            (0 if classify else 1)
        ) if world or args.variant in YOLOV8_PINS or trained_obb else None
        if args.variant in YOLOV10_PINS or area:
            groups = sum(n.op_type == "Conv" for n in graph.node) - 1
        if area:
            import numpy as np
            scales = [
                op.tensors["scale"]
                for op in builder.ops
                if op.type == "channel_scale"
            ]
            if len(scales) != len(area_aliases) or not all(
                    any(
                        np.array_equal(values[row["target"]], value)
                        for value in scales)
                    for row in area_aliases):
                raise ValueError("area gamma mapping differs")
            known.update({
                index: ["scale"]
                for index, op in enumerate(builder.ops)
                if op.type == "channel_scale"
            })
        rows, fixed = replace_parameters(builder, graph, segment, pose or obb,
                                         classify, groups, known)
        head = model.model[-1]
        metadata = {
            "task":
                "classify" if classify else "segment"
                if segment else "pose" if pose else "obb" if obb else "detect",
            "nc":
                int(head.linear.out_features) if classify else int(head.nc),
            "nm":
                int(head.nm) if segment else 0,
            "nk":
                int(head.nk) if pose else 0,
            "kpt_shape":
                list(head.kpt_shape) if pose else [],
            "ne":
                int(head.ne) if obb else 0,
            "nl":
                1 if classify else int(head.nl),
            "imgsz":
                size,
            "strides": [1.] if classify else
                       [float(s) for s in head.stride.tolist()],
            "names":
                model.names,
            "world":
                int(world)
        }
    if world:
        metadata["vocab_txt"] = model.txt_feats.detach().cpu().float().reshape(
            -1).numpy()
    if classify or world or "-oiv7" in args.variant:
        import yaml
        metadata["names"] = yaml.safe_load(
            inputs["config"].read_text())["cls_classes" if args.variant ==
                                          "resnet50-cls" else "classes"]
    if isinstance(metadata["names"], list):
        metadata["names"] = dict(enumerate(metadata["names"]))
    protected = set()
    if args.variant == "yolo11s-cls":
        # Preserve the complete attention stage and classifier projection:
        # isolated head dequantization increases the source error on bus.jpg.
        if builder.layers[-2]["type"] != "C2PSA":
            raise ValueError("pinned classifier attention stage differs")
        boundary = builder.layers[-3]["op"]
        protected = {
            f"op.{index}.{name}" for index, op in enumerate(builder.ops)
            if index > boundary for name, value in op.tensors.items()
            if converter.should_quantize(f"op.{index}.{name}", value)
        }
        if not protected:
            raise ValueError("classifier attention precision recipe is empty")
    elif args.variant == "gelan-c":
        # Q8 feature/classification errors cross the original low-confidence
        # boundary. Retain those paths in F16; quantize regression heads only.
        if builder.ops[-1].type != "detect":
            raise ValueError("pinned GELAN detection head differs")

        def ancestors(index):
            visited, pending = {index}, [index]
            while pending:
                for source in builder.ops[pending.pop()].inputs:
                    if source >= 0 and source not in visited:
                        visited.add(source)
                        pending.append(source)
            return visited

        regression = set()
        for branch in builder.ops[-1].inputs:
            op = builder.ops[branch]
            if op.type != "concat" or len(op.inputs) != 2:
                raise ValueError("pinned GELAN prediction branches differ")
            reg, cls = map(ancestors, op.inputs)
            shared = reg & cls
            if not shared:
                raise ValueError("GELAN prediction feature is missing")
            regression.update(reg - ancestors(max(shared)))
        if not regression:
            raise ValueError("GELAN regression precision recipe is empty")
        protected = {
            f"op.{i}.{name}" for i, op in enumerate(builder.ops)
            if i not in regression for name, value in op.tensors.items()
            if converter.should_quantize(f"op.{i}.{name}", value)
        }
    elif args.variant == "yolov7":
        # Low-confidence small objects need the complete fine-scale feature
        # path in F16. Independent medium/large-scale branches remain Q8.
        if builder.ops[-1].type != "detect" or metadata["strides"] != [
                8., 16., 32.
        ]:
            raise ValueError("pinned YOLOv7 prediction scales differ")
        fine_scale, pending = set(), [builder.ops[-1].inputs[0]]
        while pending:
            index = pending.pop()
            if index < 0 or index in fine_scale:
                continue
            fine_scale.add(index)
            pending.extend(builder.ops[index].inputs)
        protected = {
            f"op.{i}.{name}" for i in fine_scale
            for name, value in builder.ops[i].tensors.items()
            if converter.should_quantize(f"op.{i}.{name}", value)
        }
        if not protected:
            raise ValueError("YOLOv7 fine-scale precision recipe is empty")
    if protected:
        should_quantize = converter.should_quantize
        converter.should_quantize = lambda name, value: (
            name not in protected and should_quantize(name, value))
    f16_f32_parameters = {}
    q8_f32_parameters = {}
    if args.variant in ("yolov5s", "yolo12n", "yolo12s", "yolo12x"):
        if builder.ops[-1].type != "detect":
            raise ValueError("pinned area-attention detection head differs")
        first_upsample = next(
            i for i, op in enumerate(builder.ops) if op.type == "upsample")
        if args.variant == "yolo12n":
            # Retain F32 backbone features and F16 neck/prediction paths.
            # Only the final attention feed-forward projection is quantized.
            attention = [
                i for i, op in enumerate(builder.ops)
                if op.type == "psa_attention"
            ]
            if not attention or [
                    op.type
                    for op in builder.ops[attention[-1] + 1:attention[-1] + 5]
            ] != ["add", "conv", "conv", "add"]:
                raise ValueError("pinned final attention projection differs")
            quantized = attention[-1] + 3
            keep = set(range(len(builder.ops))) - {quantized}
            f16_f32_parameters = {
                f"op.{i}.{name}": value
                for i, op in enumerate(builder.ops[:first_upsample])
                for name, value in op.tensors.items()
                if value.ndim >= 2
            }
            q8_f32_parameters = {
                name: value
                for name, value in f16_f32_parameters.items()
                if not name.startswith(f"op.{quantized}.")
            }
        elif args.variant == "yolo12x":
            # A source target lies immediately above the low confidence bound.
            # Retain backbone and prediction parameters, including their
            # incoming feature projections, in F32.
            head = set()
            for index in builder.ops[-1].inputs:
                if builder.ops[index].type != "concat":
                    raise ValueError("pinned detection branch differs")
                for source in builder.ops[index].inputs:
                    while builder.ops[source].type == "conv":
                        head.add(source)
                        source = builder.ops[source].inputs[0]
            if not head:
                raise ValueError("pinned detection projections are empty")
            head_start = min(head)
            keep = set()
            f16_f32_parameters = {
                f"op.{i}.{name}": value for i, op in enumerate(builder.ops)
                for name, value in op.tensors.items()
                if value.ndim >= 2 and (i < first_upsample or i >= head_start)
            }
        elif args.variant == "yolov5s":
            # Source-sensitive low-confidence targets need F32 backbone
            # features; the multi-scale neck and heads remain F16.
            keep = set()
            f16_f32_parameters = {
                f"op.{i}.{name}": value
                for i, op in enumerate(builder.ops[:first_upsample])
                for name, value in op.tensors.items()
                if value.ndim >= 2
            }
        else:
            # Keep the area-attention feed-forward matrices quantized while
            # retaining the source-sensitive feature and prediction paths.
            mlp = set()
            for i, op in enumerate(builder.ops):
                if op.type != "psa_attention":
                    continue
                if [item.type for item in builder.ops[i + 1:i + 5]
                   ] != ["add", "conv", "conv", "add"]:
                    raise ValueError(
                        "pinned area-attention feed-forward stage differs")
                mlp.update((i + 2, i + 3))
            if not mlp:
                raise ValueError("area-attention feed-forward recipe is empty")
            keep = set(range(len(builder.ops))) - mlp
        protected = {
            f"op.{i}.{name}" for i in keep
            for name, value in builder.ops[i].tensors.items()
            if converter.should_quantize(f"op.{i}.{name}", value)
        }
        should_quantize = converter.should_quantize
        converter.should_quantize = lambda name, value: (
            name not in protected and should_quantize(name, value))
    args.output.mkdir(parents=True, exist_ok=True)
    written = []
    for quantization, path in zip(quantizations, outputs):
        converter.write_gguf(str(path), args.variant + "-source", builder,
                             metadata, quantization)
        full_precision = (f16_f32_parameters if quantization == "f16" else
                          q8_f32_parameters if quantization == "q8_0" else {})
        if full_precision or face:
            import gguf
            import numpy as np
            temporary = path.with_suffix(".mixed.gguf")
            reader = gguf.GGUFReader(str(path))
            writer = gguf.GGUFWriter(str(temporary), "yolo")
            for key, field in reader.fields.items():
                if key.startswith("GGUF.") or key == "general.architecture":
                    continue
                writer.add_key_value(
                    key, field.contents(), field.types[0],
                    field.types[-1] if len(field.types) > 1 else None)
            if face:
                writer.add_uint32("yolo.input_width", metadata["input_width"])
                writer.add_uint32("yolo.input_height", metadata["input_height"])
                writer.add_array("yolo.keypoint_names",
                                 metadata["keypoint_names"])
                writer.add_string("yolo.pose_annotation_style",
                                  "face_landmarks")
            for tensor in reader.tensors:
                if tensor.name in full_precision:
                    writer.add_tensor(tensor.name,
                                      np.ascontiguousarray(
                                          full_precision[tensor.name]),
                                      raw_dtype=gguf.GGMLQuantizationType.F32)
                else:
                    writer.add_tensor(tensor.name,
                                      tensor.data,
                                      raw_dtype=tensor.tensor_type)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            del reader
            temporary.replace(path)
        written.append({
            "file": path.name,
            "sha256": sha256(path),
            "size_bytes": path.stat().st_size,
            "quantization": quantization
        })
    report = {
        "status":
            "CONVERTED_NOT_INFERENCE_QUALIFIED",
        "inputs":
            pins,
        "source_revision":
            SOURCE_REVISION,
        "converter_revision":
            CONVERTER_REVISION,
        "learnable_convolutions":
            rows,
        "fixed_dfl":
            fixed,
        "all_source_parameters_consumed":
            source_selection is None or anchor_based or distance_based
            or native_classify or hyper or frozen_world,
        "all_selected_source_parameters_consumed":
            True,
        "source_selection":
            source_selection,
        "folded_world_parameters":
            folds,
        "area_gamma_parameters":
            area_aliases,
        "q8_f16_parameters":
            sorted(protected),
        "f16_f32_parameters":
            sorted(f16_f32_parameters),
        "q8_f32_parameters":
            sorted(q8_f32_parameters),
        "outputs":
            written
    }
    receipt.write_text(json.dumps(report, indent=2) + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
