from datetime import datetime

checkpoints = {
    3: {
        "STID": "b83a4aef4b5523b7119d1047d2862c07",
        "STIDformer": "82e5cf04d7c5e4b4610de32a21e26066",
        "FPNSTID": "96d093a0d9af7f12948317bf7aa920ba",
        "STIP": "5604da4b33f39cd49f40c1afe4f5afa4",
    },
    4: {
        "STID": "3d0638e2b7ddc949a5a7f773acac6cc3",
        "STIDformer": "ebb7a7134545e573ece70f0d96f35466",
        "FPNSTID": "cb20f44cd80563c632d102b0a85ba15f",
        "STIP": "60d31d0e59b2dccb2cd096eb7e17bab3",
    },
    7: {
        "STID": "e9062bb6d906325ad12f94471e8996f1",
        "STIDformer": "29cd0c3eee10702b85ccc5b229d89c9f",
        "FPNSTID": "0102d5587369a5e11f744069f1d9dce7",
        "STIP": "439196e81e8346f1566a406abb32a966",
    },
    8: {
        "STID": "89d62aec0efb56cecf1c33b23f01917a",
        "STIDformer": "a05ed2b926d907b569880106216a1207",
        "FPNSTID": "60ed72289ebc631a89def44ba9d315a5",
        "STIP": "b2511950aa77eaf308f1a3a5930409c2",
    },
}

checkpoints_downsample = {
    3: {
        "STIP_358": checkpoints[3]["STIDformer"],
        "STIP_358_358": "03fcb1dcf0848564971a5285f39d3a79",
        "STIP_358_358_358": "fe9618b65f23db977fb2b17d433a6a7d",
        "STIP_358_358_358_358": checkpoints[3]["STIP"],
        "STIP_358_250_200_150": "e691a319cdd6cc790deb82f16b4ca0c4",
        "STIP_358_300_300_300": "fdeb47be8fc717021cb43b27bc7c1acc",
    },
    4: {
        "STIP_307": checkpoints[4]["STIDformer"],
        "STIP_307_307": "57e54b8fa124a8efad8d64c0ee90b985",
        "STIP_307_307_307": "ab5977cf3f8f2a2751531debfd8b5da7",
        "STIP_307_307_307_307": checkpoints[4]["STIP"],
        "STIP_307_200_150_100": "f8ef9148721858fd6f8b2d79fc2bcd33",
    },
    7: {
        "STIP_883": checkpoints[7]["STIDformer"],
        "STIP_883_883": "a5a83bba5b05a6f76057257ba762781f",
        "STIP_883_883_883": "e99e0e5e70185f9dade9a71082d08b20",
        "STIP_883_700_700": "757b97c2815121444c4298563780600e",
        "STIP_883_700_650": "9d07e33e29fea376b7382a08b3bdc2d1",
        "STIP_883_700_600": "d766530cb414e5620aa92d90100e3f24",
        "STIP_883_883_883_883": checkpoints[7]["STIP"],
        "STIP_883_700_650_600": "bd8955ab0637b26ec4af878d236eea01",
        "STIP_883_600_500_400": "73687dcbdc4f5a5de2251b793f9c3fd3",
        "STIP_883_700_600_500": "eae1290ceaedfc5070d4f364968c86dd",
        "STIP_883_700_700_700": "43e7789b39bcf5a9209b1830427e2b27",
        "STIP_883_500_300_200": "78adead86c6b3a79d39dc76df552c69d",
        "STIP_883_600_600_600": "bed0b3c9ee99a5342bc22e805d7f1ffa",
        "STIP_883_500_500_500": "caefc0445cfcbc9ac74743db0923b120",
    },
    8: {
        "STIP_170": checkpoints[8]["STIDformer"],
        "STIP_170_170": "8272c0fdeef25c0248328f13d8bfa7be",
        "STIP_170_170_170": "a8311870f2d3f198142e81c2c470c980",
        "STIP_170_170_170_170": checkpoints[8]["STIP"],
        "STIP_170_100_100_100": "58dd71a97e3d431cdd5b2e8aa847c477",
        "STIP_170_100_50_20": "6034186bfb7ec7947ee39ac919520742",
    }
}

dataset_configs = {
    3: {
        "node_num": 358,
        "timesteps_num": 26208,
        "start_date": datetime(2018, 9, 1)
    },
    4: {
        "node_num": 307,
        "timesteps_num": 16992,
        "start_date": datetime(2018, 1, 1)
    },
    7: {
        "node_num": 883,
        "timesteps_num": 28224,
        "start_date": datetime(2017, 5, 1)
    },
    8: {
        "node_num": 170,
        "timesteps_num": 17856,
        "start_date": datetime(2016, 7, 1)
    }
}
