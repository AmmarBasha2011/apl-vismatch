"""مولّد تلقائياً — مكتبة vismatch لـ APL.

مكتبة vismatch للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية vismatch، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

VISMATCH_FUNCS = {
    "فيسماتش_أساس_ماتشير_أساس_ماتشير": "vismatch.base_matcher.BaseMatcher",
    "فيسماتش_أساس_ماتشير_أساس_ماتشير_تشيك_أنواع": "vismatch.base_matcher.BaseMatcher.check_types",
    "فيسماتش_أساس_ماتشير_أساس_ماتشير_تشيك_شابيس": "vismatch.base_matcher.BaseMatcher.check_shapes",
    "فيسماتش_أساس_ماتشير_أساس_ماتشير_جلب_يمبتي_اري_يف_لاشيء": "vismatch.base_matcher.BaseMatcher.get_empty_array_if_none",
    "فيسماتش_أساس_ماتشير_أساس_ماتشير_حمّل_يماج": "vismatch.base_matcher.BaseMatcher.load_image",
    "فيسماتش_أساس_ماتشير_أساس_ماتشير_ريسكال_كوردس": "vismatch.base_matcher.BaseMatcher.rescale_coords",
    "فيسماتش_أساس_ماتشير_أساس_ماتشير_فوروارد": "vismatch.base_matcher.BaseMatcher.forward",
    "فيسماتش_أساس_ماتشير_أساس_ماتشير_كومبوت_رانساك": "vismatch.base_matcher.BaseMatcher.compute_ransac",
    "فيسماتش_أساس_ماتشير_أساس_ماتشير_يكستراكت": "vismatch.base_matcher.BaseMatcher.extract",
    "فيسماتش_أساس_ماتشير_ينسيمبل_ماتشير": "vismatch.base_matcher.EnsembleMatcher",
    "فيسماتش_تيمبلات_جديد_ماتشير": "vismatch.TEMPLATE.NewMatcher",
    "فيسماتش_تيمبلات_جديد_ماتشير_بريبروسيس": "vismatch.TEMPLATE.NewMatcher.preprocess",
    "فيسماتش_تيمبلات_جديد_ماتشير_جلب_ويغتس": "vismatch.TEMPLATE.NewMatcher.get_weights",
    "فيسماتش_جلب_فيرسيون": "vismatch.get_version",
    "فيسماتش_جلب_ماتشير": "vismatch.get_matcher",
    "فيسماتش_فيز_أضف_نص": "vismatch.viz.add_text",
    "فيسماتش_فيز_بلوت_كيبوينتس": "vismatch.viz.plot_keypoints",
    "فيسماتش_فيز_بلوت_مطابقات": "vismatch.viz.plot_matches",
    "فيسماتش_فيز_بلوت_يماجيس": "vismatch.viz.plot_images",
    "فيسماتش_فيز_ساف_بلوت": "vismatch.viz.save_plot",
    "فيسماتش_فيز_ستيتش": "vismatch.viz.stitch",
    "فيسماتش_وتيلس_أضف_إلى_مسار": "vismatch.utils.add_to_path",
    "فيسماتش_وتيلس_إلى_بكس_كوردس": "vismatch.utils.to_px_coords",
    "فيسماتش_وتيلس_إلى_تينسور": "vismatch.utils.to_tensor",
    "فيسماتش_وتيلس_إلى_تينسور_يماج": "vismatch.utils.to_tensor_image",
    "فيسماتش_وتيلس_إلى_ديفيك": "vismatch.utils.to_device",
    "فيسماتش_وتيلس_إلى_نورماليزيد_كوردس": "vismatch.utils.to_normalized_coords",
    "فيسماتش_وتيلس_إلى_نومبي": "vismatch.utils.to_numpy",
    "فيسماتش_وتيلس_باتش_عينة_كيبوينتس_ديفيك": "vismatch.utils.patch_sample_keypoints_device",
    "فيسماتش_وتيلس_بريم_كوبلاس_قبل_تينسورفلو": "vismatch.utils.prime_cublas_before_tensorflow",
    "فيسماتش_وتيلس_جلب_افتراضي_ديفيك": "vismatch.utils.get_default_device",
    "فيسماتش_وتيلس_جلب_يماج_أزواج_باثس": "vismatch.utils.get_image_pairs_paths",
    "فيسماتش_وتيلس_حشو_يماجيس_إلى_سام_شاب": "vismatch.utils.pad_images_to_same_shape",
    "فيسماتش_وتيلس_حمّل_مودول": "vismatch.utils.load_module",
    "فيسماتش_وتيلس_ديسابل_كسفورميرس": "vismatch.utils.disable_xformers",
    "فيسماتش_وتيلس_راوت_لينالج_ينف_ثراوغ_كبو": "vismatch.utils.route_linalg_inv_through_cpu",
    "فيسماتش_وتيلس_ريسيز_إلى_ديفيسيبل": "vismatch.utils.resize_to_divisible",
    "فيسماتش_وتيلس_ضبط_ديفيك_جلوبالس": "vismatch.utils.set_device_globals",
    "فيسماتش_وتيلس_فلو_إلى_مطابقات": "vismatch.utils.flow_to_matches",
    "فيسماتش_وتيلس_فورك_عشري_32": "vismatch.utils.force_float32",
    "فيسماتش_وتيلس_لوير_إعداد": "vismatch.utils.lower_config",
    "فيسماتش_وتيلس_هيد_جبو_فروم_تينسورفلو": "vismatch.utils.hide_gpu_from_tensorflow",
    "فيسماتش_يم_موديلس_اسبانفورمير_اسبانفورمير_ماتشير": "vismatch.im_models.aspanformer.AspanformerMatcher",
    "فيسماتش_يم_موديلس_اسبانفورمير_اسبانفورمير_ماتشير_بريبروسيس": "vismatch.im_models.aspanformer.AspanformerMatcher.preprocess",
    "فيسماتش_يم_موديلس_اف_ستيريرس_اف_ستيرير_ماتشير": "vismatch.im_models.aff_steerers.AffSteererMatcher",
    "فيسماتش_يم_موديلس_اف_ستيريرس_اف_ستيرير_ماتشير_بريبروسيس": "vismatch.im_models.aff_steerers.AffSteererMatcher.preprocess",
    "فيسماتش_يم_موديلس_اف_ستيريرس_اف_ستيرير_ماتشير_بويلد_ماتشير": "vismatch.im_models.aff_steerers.AffSteererMatcher.build_matcher",
    "فيسماتش_يم_موديلس_اف_ستيريرس_اف_ستيرير_ماتشير_حمّل_ستيرير": "vismatch.im_models.aff_steerers.AffSteererMatcher.load_steerer",
    "فيسماتش_يم_موديلس_توبيكفم_توبيك_FM_ماتشير": "vismatch.im_models.topicfm.TopicFMMatcher",
    "فيسماتش_يم_موديلس_توبيكفم_توبيك_FM_ماتشير_بريبروسيس": "vismatch.im_models.topicfm.TopicFMMatcher.preprocess",
    "فيسماتش_يم_موديلس_جيم_GIM_DKM": "vismatch.im_models.gim.GIM_DKM",
    "فيسماتش_يم_موديلس_جيم_GIM_DKM_بريبروسيس": "vismatch.im_models.gim.GIM_DKM.preprocess",
    "فيسماتش_يم_موديلس_جيم_GIM_DKM_حمّل_ويغتس": "vismatch.im_models.gim.GIM_DKM.load_weights",
    "فيسماتش_يم_موديلس_جيم_GIM_ليغت_جلوي": "vismatch.im_models.gim.GIM_LightGlue",
    "فيسماتش_يم_موديلس_جيم_GIM_ليغت_جلوي_بريبروسيس": "vismatch.im_models.gim.GIM_LightGlue.preprocess",
    "فيسماتش_يم_موديلس_جيم_GIM_ليغت_جلوي_حمّل_ويغتس": "vismatch.im_models.gim.GIM_LightGlue.load_weights",
    "فيسماتش_يم_موديلس_داد_دا_D_ماتشير": "vismatch.im_models.dad.DaDMatcher",
    "فيسماتش_يم_موديلس_دوستير_دوست_3_ر_ماتشير": "vismatch.im_models.duster.Dust3rMatcher",
    "فيسماتش_يم_موديلس_دوستير_دوست_3_ر_ماتشير_بريبروسيس": "vismatch.im_models.duster.Dust3rMatcher.preprocess",
    "فيسماتش_يم_موديلس_ديدود_ديدود_كورنيا_ماتشير": "vismatch.im_models.dedode.DedodeKorniaMatcher",
    "فيسماتش_يم_موديلس_ديدود_ديدود_كورنيا_ماتشير_بريبروسيس": "vismatch.im_models.dedode.DedodeKorniaMatcher.preprocess",
    "فيسماتش_يم_موديلس_ديدود_ديدود_ماتشير": "vismatch.im_models.dedode.DedodeMatcher",
    "فيسماتش_يم_موديلس_ديدود_ديدود_ماتشير_بريبروسيس": "vismatch.im_models.dedode.DedodeMatcher.preprocess",
    "فيسماتش_يم_موديلس_راكو_را_كو_ليغت_جلوي": "vismatch.im_models.raco.RaCoLightGlue",
    "فيسماتش_يم_موديلس_رد_RDD_ثيرد_بارتي_ماتشير": "vismatch.im_models.rdd.RDD_ThirdPartyMatcher",
    "فيسماتش_يم_موديلس_رد_RDD_ثيرد_بارتي_ماتشير_بريبروسيس": "vismatch.im_models.rdd.RDD_ThirdPartyMatcher.preprocess",
    "فيسماتش_يم_موديلس_رد_RDD_ليغت_جلوي_ماتشير": "vismatch.im_models.rdd.RDD_LightGlueMatcher",
    "فيسماتش_يم_موديلس_رد_RDD_ماتشير": "vismatch.im_models.rdd.RDDMatcher",
    "فيسماتش_يم_موديلس_رد_RDD_ماتشير_بريبروسيس": "vismatch.im_models.rdd.RDDMatcher.preprocess",
    "فيسماتش_يم_موديلس_روما_تيني_روما_ماتشير": "vismatch.im_models.roma.TinyRomaMatcher",
    "فيسماتش_يم_موديلس_روما_تيني_روما_ماتشير_بريبروسيس": "vismatch.im_models.roma.TinyRomaMatcher.preprocess",
    "فيسماتش_يم_موديلس_روما_روما_ماتشير": "vismatch.im_models.roma.RomaMatcher",
    "فيسماتش_يم_موديلس_روما_روما_ماتشير_بريبروسيس": "vismatch.im_models.roma.RomaMatcher.preprocess",
    "فيسماتش_يم_موديلس_روما_روما_ماتشير_كومبوت_بادينج": "vismatch.im_models.roma.RomaMatcher.compute_padding",
    "فيسماتش_يم_موديلس_روماف_2_رو_ما_V_2_ماتشير": "vismatch.im_models.romav2.RoMaV2Matcher",
    "فيسماتش_يم_موديلس_روماف_2_رو_ما_V_2_ماتشير_بريبروسيس": "vismatch.im_models.romav2.RoMaV2Matcher.preprocess",
    "فيسماتش_يم_موديلس_ريب_RIPE_ماتشير": "vismatch.im_models.ripe.RIPEMatcher",
    "فيسماتش_يم_موديلس_ريب_RIPE_ماتشير_بريبروسيس": "vismatch.im_models.ripe.RIPEMatcher.preprocess",
    "فيسماتش_يم_موديلس_ريديماتش_REDI_طابق_ماتشير": "vismatch.im_models.redimatch.REDIMatchMatcher",
    "فيسماتش_يم_موديلس_سانديسك_SAN_ديسك_ماتشير": "vismatch.im_models.sandesc.SANDescMatcher",
    "فيسماتش_يم_موديلس_ستيريرس_ستيرير_ماتشير": "vismatch.im_models.steerers.SteererMatcher",
    "فيسماتش_يم_موديلس_ستيريرس_ستيرير_ماتشير_بريبروسيس": "vismatch.im_models.steerers.SteererMatcher.preprocess",
    "فيسماتش_يم_موديلس_ستيريرس_ستيرير_ماتشير_بويلد_ماتشير": "vismatch.im_models.steerers.SteererMatcher.build_matcher",
    "فيسماتش_يم_موديلس_سي_2_لوفتر_سي_2_لو_FTR_ماتشير": "vismatch.im_models.se2loftr.Se2LoFTRMatcher",
    "فيسماتش_يم_موديلس_سي_2_لوفتر_سي_2_لو_FTR_ماتشير_بريبروسيس": "vismatch.im_models.se2loftr.Se2LoFTRMatcher.preprocess",
    "فيسماتش_يم_موديلس_سي_2_لوفتر_سي_2_لو_FTR_ماتشير_حمّل_موديل": "vismatch.im_models.se2loftr.Se2LoFTRMatcher.load_model",
    "فيسماتش_يم_موديلس_سيلك_VGG_باكبون": "vismatch.im_models.silk.VGGBackbone",
    "فيسماتش_يم_موديلس_سيلك_VGG_باكبون_فوروارد": "vismatch.im_models.silk.VGGBackbone.forward",
    "فيسماتش_يم_موديلس_سيلك_VGG_بلوك": "vismatch.im_models.silk.VGGBlock",
    "فيسماتش_يم_موديلس_سيلك_VGG_بلوك_فوروارد": "vismatch.im_models.silk.VGGBlock.forward",
    "فيسماتش_يم_موديلس_سيلك_حمّل_سيلك_موديل": "vismatch.im_models.silk.load_silk_model",
    "فيسماتش_يم_موديلس_سيلك_ديتيكتور_رأس": "vismatch.im_models.silk.DetectorHead",
    "فيسماتش_يم_موديلس_سيلك_ديتيكتور_رأس_فوروارد": "vismatch.im_models.silk.DetectorHead.forward",
    "فيسماتش_يم_موديلس_سيلك_ديسكريبتور_رأس": "vismatch.im_models.silk.DescriptorHead",
    "فيسماتش_يم_موديلس_سيلك_ديسكريبتور_رأس_فوروارد": "vismatch.im_models.silk.DescriptorHead.forward",
    "فيسماتش_يم_موديلس_سيلك_سي_LK_موديل": "vismatch.im_models.silk.SiLKModel",
    "فيسماتش_يم_موديلس_سيلك_سي_LK_موديل_فوروارد": "vismatch.im_models.silk.SiLKModel.forward",
    "فيسماتش_يم_موديلس_سيلك_سيلك_ماتشير": "vismatch.im_models.silk.SilkMatcher",
    "فيسماتش_يم_موديلس_سيلك_سيلك_ماتشير_بريبروسيس": "vismatch.im_models.silk.SilkMatcher.preprocess",
    "فيسماتش_يم_موديلس_سيلك_سيمبل_نمس": "vismatch.im_models.silk.simple_nms",
    "فيسماتش_يم_موديلس_سيلك_طابق_ديسكريبتورس_من": "vismatch.im_models.silk.match_descriptors_mnn",
    "فيسماتش_يم_موديلس_سيلك_عينة_ديسكريبتورس": "vismatch.im_models.silk.sample_descriptors",
    "فيسماتش_يم_موديلس_سيلك_يكستراكت_كيبوينتس": "vismatch.im_models.silk.extract_keypoints",
    "فيسماتش_يم_موديلس_فليكسجلوي_فليكس_جلوي_ماتشير": "vismatch.im_models.flexglue.FlexGlueMatcher",
    "فيسماتش_يم_موديلس_كسفيت_ستيريرس_كس_فيت_ستيريرس_ماتشير": "vismatch.im_models.xfeat_steerers.xFeatSteerersMatcher",
    "فيسماتش_يم_موديلس_كسفيت_ستيريرس_كس_فيت_ستيريرس_ماتشير_بريبروسيس": "vismatch.im_models.xfeat_steerers.xFeatSteerersMatcher.preprocess",
    "فيسماتش_يم_موديلس_كسفيت_ستيريرس_كس_فيت_ستيريرس_ماتشير_دونلود_ويغتس": "vismatch.im_models.xfeat_steerers.xFeatSteerersMatcher.download_weights",
    "فيسماتش_يم_موديلس_كسفيت_كس_فيت_ماتشير": "vismatch.im_models.xfeat.xFeatMatcher",
    "فيسماتش_يم_موديلس_كسفيت_كس_فيت_ماتشير_بريبروسيس": "vismatch.im_models.xfeat.xFeatMatcher.preprocess",
    "فيسماتش_يم_موديلس_كسوفتر_كسو_FTR_ماتشير": "vismatch.im_models.xoftr.XoFTRMatcher",
    "فيسماتش_يم_موديلس_كسوفتر_كسو_FTR_ماتشير_بريبروسيس": "vismatch.im_models.xoftr.XoFTRMatcher.preprocess",
    "فيسماتش_يم_موديلس_كسوفتر_كسو_FTR_ماتشير_بويلد_ماتشير": "vismatch.im_models.xoftr.XoFTRMatcher.build_matcher",
    "فيسماتش_يم_موديلس_كليد_CLIDD_ماتشير": "vismatch.im_models.clidd.CLIDDMatcher",
    "فيسماتش_يم_موديلس_كورنيا_دي_دو_دي_ليغت_جلوي": "vismatch.im_models.kornia.DeDoDeLightGlue",
    "فيسماتش_يم_موديلس_كورنيا_دي_دو_دي_ليغت_جلوي_بريبروسيس": "vismatch.im_models.kornia.DeDoDeLightGlue.preprocess",
    "فيسماتش_يم_موديلس_كيبت_2_سوبكس_سوبير_بوينت_دينس": "vismatch.im_models.keypt2subpx.SuperPointDense",
    "فيسماتش_يم_موديلس_كيبت_2_سوبكس_سوبير_بوينت_دينس_بريبروسيس": "vismatch.im_models.keypt2subpx.SuperPointDense.preprocess",
    "فيسماتش_يم_موديلس_كيبت_2_سوبكس_سوبير_بوينت_دينس_جلب_سكوريماب": "vismatch.im_models.keypt2subpx.SuperPointDense.get_scoremap",
    "فيسماتش_يم_موديلس_كيبت_2_سوبكس_كيبت_2_سوبكس_ماتشير": "vismatch.im_models.keypt2subpx.Keypt2SubpxMatcher",
    "فيسماتش_يم_موديلس_كيبت_2_سوبكس_كيبت_2_سوبكس_ماتشير_جلب_سكوريماب": "vismatch.im_models.keypt2subpx.Keypt2SubpxMatcher.get_scoremap",
    "فيسماتش_يم_موديلس_كيبت_2_سوبكس_كيبت_2_سوبكس_ماتشير_جلب_طابق_يدكس": "vismatch.im_models.keypt2subpx.Keypt2SubpxMatcher.get_match_idxs",
    "فيسماتش_يم_موديلس_لوفتر_لوفتر_ماتشير": "vismatch.im_models.loftr.LoftrMatcher",
    "فيسماتش_يم_موديلس_لوفتر_لوفتر_ماتشير_بريبروسيس": "vismatch.im_models.loftr.LoftrMatcher.preprocess",
    "فيسماتش_يم_موديلس_لوما_لو_ما_ماتشير": "vismatch.im_models.loma.LoMaMatcher",
    "فيسماتش_يم_موديلس_لوما_لو_ما_ماتشير_بريبروسيس": "vismatch.im_models.loma.LoMaMatcher.preprocess",
    "فيسماتش_يم_موديلس_ليسرد_LISRD_ماتشير": "vismatch.im_models.lisrd.LISRDMatcher",
    "فيسماتش_يم_موديلس_ليسرد_LISRD_ماتشير_بريبروسيس": "vismatch.im_models.lisrd.LISRDMatcher.preprocess",
    "فيسماتش_يم_موديلس_ليغتجلوي_اليكيد_ليغت_جلوي": "vismatch.im_models.lightglue.AlikedLightGlue",
    "فيسماتش_يم_موديلس_ليغتجلوي_دوجنيت_ليغت_جلوي": "vismatch.im_models.lightglue.DognetLightGlue",
    "فيسماتش_يم_موديلس_ليغتجلوي_ديسك_ليغت_جلوي": "vismatch.im_models.lightglue.DiskLightGlue",
    "فيسماتش_يم_موديلس_ليغتجلوي_سوبيربوينت_ليغت_جلوي": "vismatch.im_models.lightglue.SuperpointLightGlue",
    "فيسماتش_يم_موديلس_ليغتجلوي_سيفت_ليغت_جلوي": "vismatch.im_models.lightglue.SiftLightGlue",
    "فيسماتش_يم_موديلس_ليغتجلوي_ليغت_جلوي_أساس": "vismatch.im_models.lightglue.LightGlueBase",
    "فيسماتش_يم_موديلس_ليفتفيت_ليفت_فيت_توب_K": "vismatch.im_models.liftfeat.LiftFeatTopK",
    "فيسماتش_يم_موديلس_ليفتفيت_ليفت_فيت_توب_K_يكستراكت": "vismatch.im_models.liftfeat.LiftFeatTopK.extract",
    "فيسماتش_يم_موديلس_ليفتفيت_ليفت_فيت_ماتشير": "vismatch.im_models.liftfeat.LiftFeatMatcher",
    "فيسماتش_يم_موديلس_ليفتفيت_ليفت_فيت_ماتشير_بريبروسيس": "vismatch.im_models.liftfeat.LiftFeatMatcher.preprocess",
    "فيسماتش_يم_موديلس_ماتشانيثينج_بروسيس_ريسيز": "vismatch.im_models.matchanything.process_resize",
    "فيسماتش_يم_موديلس_ماتشانيثينج_حشو_بوتوم_يمين": "vismatch.im_models.matchanything.pad_bottom_right",
    "فيسماتش_يم_موديلس_ماتشانيثينج_ريسيز": "vismatch.im_models.matchanything.resize",
    "فيسماتش_يم_موديلس_ماتشانيثينج_ريسيز_يماج": "vismatch.im_models.matchanything.resize_image",
    "فيسماتش_يم_موديلس_ماتشانيثينج_طابق_انيثينج_ماتشير": "vismatch.im_models.matchanything.MatchAnythingMatcher",
    "فيسماتش_يم_موديلس_ماتشانيثينج_طابق_انيثينج_ماتشير_بريبروسيس": "vismatch.im_models.matchanything.MatchAnythingMatcher.preprocess",
    "فيسماتش_يم_موديلس_ماتشفورمير_ماتشفورمير_ماتشير": "vismatch.im_models.matchformer.MatchformerMatcher",
    "فيسماتش_يم_موديلس_ماتشفورمير_ماتشفورمير_ماتشير_بريبروسيس": "vismatch.im_models.matchformer.MatchformerMatcher.preprocess",
    "فيسماتش_يم_موديلس_ماتشفورمير_ماتشفورمير_ماتشير_حمّل_موديل": "vismatch.im_models.matchformer.MatchformerMatcher.load_model",
    "فيسماتش_يم_موديلس_ماستير_ماست_3_ر_ماتشير": "vismatch.im_models.master.Mast3rMatcher",
    "فيسماتش_يم_موديلس_ماستير_ماست_3_ر_ماتشير_بريبروسيس": "vismatch.im_models.master.Mast3rMatcher.preprocess",
    "فيسماتش_يم_موديلس_مينيما_مينيما_روما_ماتشير": "vismatch.im_models.minima.MINIMARomaMatcher",
    "فيسماتش_يم_موديلس_مينيما_مينيما_روما_ماتشير_بريبروسيس": "vismatch.im_models.minima.MINIMARomaMatcher.preprocess",
    "فيسماتش_يم_موديلس_مينيما_مينيما_سوبيربوينت_ليغت_جلوي_ماتشير": "vismatch.im_models.minima.MINIMASuperpointLightGlueMatcher",
    "فيسماتش_يم_موديلس_مينيما_مينيما_سوبيربوينت_ليغت_جلوي_ماتشير_بريبروسيس": "vismatch.im_models.minima.MINIMASuperpointLightGlueMatcher.preprocess",
    "فيسماتش_يم_موديلس_مينيما_مينيما_كسو_FTR_ماتشير": "vismatch.im_models.minima.MINIMAXoFTRMatcher",
    "فيسماتش_يم_موديلس_مينيما_مينيما_كسو_FTR_ماتشير_بريبروسيس": "vismatch.im_models.minima.MINIMAXoFTRMatcher.preprocess",
    "فيسماتش_يم_موديلس_مينيما_مينيما_لو_FTR_ماتشير": "vismatch.im_models.minima.MINIMALoFTRMatcher",
    "فيسماتش_يم_موديلس_مينيما_مينيما_لو_FTR_ماتشير_بريبروسيس": "vismatch.im_models.minima.MINIMALoFTRMatcher.preprocess",
    "فيسماتش_يم_موديلس_مينيما_مينيما_ماتشير": "vismatch.im_models.minima.MINIMAMatcher",
    "فيسماتش_يم_موديلس_هاندكرافتيد_سيفت_NN_ماتشير": "vismatch.im_models.handcrafted.SiftNNMatcher",
    "فيسماتش_يم_موديلس_هاندكرافتيد_هاندكرافتيد_أساس_ماتشير": "vismatch.im_models.handcrafted.HandcraftedBaseMatcher",
    "فيسماتش_يم_موديلس_هاندكرافتيد_هاندكرافتيد_أساس_ماتشير_بريبروسيس": "vismatch.im_models.handcrafted.HandcraftedBaseMatcher.preprocess",
    "فيسماتش_يم_موديلس_هاندكرافتيد_ورب_NN_ماتشير": "vismatch.im_models.handcrafted.OrbNNMatcher",
    "فيسماتش_يم_موديلس_وبال_UPAL_ماتشير": "vismatch.im_models.upal.UPALMatcher",
    "فيسماتش_يم_موديلس_وفم_UFM_ماتشير": "vismatch.im_models.ufm.UFMMatcher",
    "فيسماتش_يم_موديلس_وفم_UFM_ماتشير_بريبروسيس": "vismatch.im_models.ufm.UFMMatcher.preprocess",
    "فيسماتش_يم_موديلس_يدم_EDM_ماتشير": "vismatch.im_models.edm.EDMMatcher",
    "فيسماتش_يم_موديلس_يدم_EDM_ماتشير_بريبروسيس": "vismatch.im_models.edm.EDMMatcher.preprocess",
    "فيسماتش_يم_موديلس_يدم_EDM_ماتشير_بويلد_ماتشير": "vismatch.im_models.edm.EDMMatcher.build_matcher",
    "فيسماتش_يم_موديلس_يفيسينت_لوفتر_يفيسينت_لو_FTR_ماتشير": "vismatch.im_models.efficient_loftr.EfficientLoFTRMatcher",
    "فيسماتش_يم_موديلس_يفيسينت_لوفتر_يفيسينت_لو_FTR_ماتشير_بريبروسيس": "vismatch.im_models.efficient_loftr.EfficientLoFTRMatcher.preprocess",
    "فيسماتش_يم_موديلس_يفيسينت_لوفتر_يفيسينت_لو_FTR_ماتشير_جلب_بريسيسيون": "vismatch.im_models.efficient_loftr.EfficientLoFTRMatcher.get_precision",
    "فيسماتش_يمبورت_ساندبوكس_ساندبوكسيد_غلاف_فيندير": "vismatch.import_sandbox.SandboxedWrapperFinder",
    "فيسماتش_يمبورت_ساندبوكس_ساندبوكسيد_غلاف_فيندير_جد_سبيك": "vismatch.import_sandbox.SandboxedWrapperFinder.find_spec",
    "فيسماتش_يمبورت_ساندبوكس_ساندبوكسيد_ميثود": "vismatch.import_sandbox.sandboxed_method",
    "فيسماتش_يمبورت_ساندبوكس_يمبورت_ساندبوكس": "vismatch.import_sandbox.ImportSandbox",
    "فيسماتش_يمبورت_ساندبوكس_يمبورت_ساندبوكس_أضف_مسار": "vismatch.import_sandbox.ImportSandbox.add_path",
    "فيسماتش_يمبورت_ساندبوكس_يمبورت_ساندبوكس_اكتيف": "vismatch.import_sandbox.ImportSandbox.active",
    "فيسماتش_يمبورت_ساندبوكس_يمبورت_ساندبوكس_جلب": "vismatch.import_sandbox.ImportSandbox.get",
}

VISMATCH_CONSTS = {
}

IMPORT_MODULES = ['vismatch', 'vismatch.TEMPLATE', 'vismatch.base_matcher', 'vismatch.im_models.aff_steerers', 'vismatch.im_models.aspanformer', 'vismatch.im_models.clidd', 'vismatch.im_models.dad', 'vismatch.im_models.dedode', 'vismatch.im_models.duster', 'vismatch.im_models.edm', 'vismatch.im_models.efficient_loftr', 'vismatch.im_models.flexglue', 'vismatch.im_models.gim', 'vismatch.im_models.handcrafted', 'vismatch.im_models.keypt2subpx', 'vismatch.im_models.kornia', 'vismatch.im_models.liftfeat', 'vismatch.im_models.lightglue', 'vismatch.im_models.lisrd', 'vismatch.im_models.loftr', 'vismatch.im_models.loma', 'vismatch.im_models.master', 'vismatch.im_models.matchanything', 'vismatch.im_models.matchformer', 'vismatch.im_models.minima', 'vismatch.im_models.raco', 'vismatch.im_models.rdd', 'vismatch.im_models.redimatch', 'vismatch.im_models.ripe', 'vismatch.im_models.roma', 'vismatch.im_models.romav2', 'vismatch.im_models.sandesc', 'vismatch.im_models.se2loftr', 'vismatch.im_models.silk', 'vismatch.im_models.steerers', 'vismatch.im_models.topicfm', 'vismatch.im_models.ufm', 'vismatch.im_models.upal', 'vismatch.im_models.xfeat', 'vismatch.im_models.xfeat_steerers', 'vismatch.im_models.xoftr', 'vismatch.import_sandbox', 'vismatch.utils', 'vismatch.viz']
IMPORT_CHECK = r"(?<![\w.])(?:vismatch)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

VISMATCH_HELP = [
    "# vismatch - مكتبة vismatch للغة APL",
]

_VISMATCH_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _vismatch_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in VISMATCH_CONSTS:
        return VISMATCH_CONSTS[word]
    if word in VISMATCH_FUNCS:
        return VISMATCH_FUNCS[word] + (open_paren or "")
    return match.group(0)


def VISMATCH_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _VISMATCH_TOKEN.sub(_vismatch_replace, text)
