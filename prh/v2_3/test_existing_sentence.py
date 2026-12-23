import sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
# load generator module
import importlib.util, pathlib
spec=importlib.util.spec_from_file_location('g', os.path.join(os.path.dirname(__file__),'generate_ctx10k_chatbot.py'))
# but the module runs on import? it has __main__ guard so no
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
generate=mod.generate

prompts=[
 'the cat found the red ball in the house',
 'the cat found the red ball',
 'the engineer remembered',
 'the dog saw the bird',
 'a man can',
]
for p in prompts:
    print(p,'->',generate(p,max_new=10))
