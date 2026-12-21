from dense import *
if __name__=='__main__':
    setup()
    assert (ROOT/'dense.exit').read_text().strip()=='0'
    assert sha(pets.out.read_bytes())==json.loads(pets.manifest.read_text())['sha256']
    for name in ['small','base']:run(name,True)
