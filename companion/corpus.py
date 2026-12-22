"""Separate files for fitting, choosing hyperparameters, tests and transfer."""
def files():
    groups = {
        'fit': 'asyncio-task codeop compileall configparser contextlib dataclasses decimal difflib enum filecmp fileinput fnmatch ftplib glob graphlib ipaddress itertools logging os pickle',
        'dev': 'base64 bdb copy doctest inspect shelve',
        'test': 'ast calendar cmd codecs dis http.client mimetypes numbers optparse pprint pydoc queue re shlex socket socketserver threading traceback typing wave'}
    for split,names in groups.items():
        for name in names.split():
            for kind in ('docs','python'):
                if kind=='python' and name in ('itertools','os','pickle','re','logging','asyncio-task','decimal'):
                    name2={'itertools':'weakref','re':'re/__init__','logging':'logging/__init__','asyncio-task':'asyncio/tasks','decimal':'_pydecimal'}.get(name,name)
                else:name2=name.replace('.','/')
                src=('Doc/library/'+name+'.rst' if kind=='docs' else 'Lib/'+name2+'.py')
                yield split,kind,name+('.rst' if kind=='docs' else '.py'),'https://raw.githubusercontent.com/python/cpython/v3.11.9/'+src
    for name in ('austen-emma','austen-persuasion','austen-sense','bible-kjv','blake-poems','bryant-stories','burgess-busterbrown','carroll-alice','chesterton-ball','chesterton-brown','chesterton-thursday','edgeworth-parents','melville-moby_dick','milton-paradise','shakespeare-caesar','shakespeare-hamlet','shakespeare-macbeth','whitman-leaves'):
        yield 'transfer','books',name+'.txt','gutenberg.zip'
books_url='https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip'
