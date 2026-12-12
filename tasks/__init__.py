"""Repository automation; product behavior belongs in library or CLI members."""

from invoke import Collection

from tasks import notebooks, quality, remote, study, test, workspace

ns = Collection.from_module(quality)
ns.add_collection(Collection.from_module(test))
ns.add_collection(Collection.from_module(workspace))
ns.add_collection(Collection.from_module(study))
ns.add_collection(Collection.from_module(notebooks))
ns.add_collection(Collection.from_module(remote))
