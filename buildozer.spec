[app]
title = AI Translator
package.name = aitranslator
package.domain = org.myai
source.dir = .
source.include_exts = py,json,pth
version = 1.0
requirements = python3,kivy,torch,tokenizers
orientation = portrait
fullscreen = 0
android.archs = arm64-v8a
android.allow_backup = True
android.skip_update = True

[buildozer]
log_level = 2
warn_on_root = 1
android.build_tools_version = 34.0.0
