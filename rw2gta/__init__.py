"""RealWorld2GTA: real-world locations to GTA V Legacy single-player maps."""
__version__ = "0.8.4-test"


def _forgiving() -> None:
    """Real outlines are sometimes so close to each other that GEOS gives up. Then a grid of a tenth of a millimetre, or a
    millimetre, solves it. Without this one bad pair of outlines would lose the whole map."""
    import functools
    import shapely
    import shapely.geometry.base

    def wrap(name):
        plain = getattr(shapely, name)
        if getattr(plain, "forgiving", False):
            return

        @functools.wraps(plain)
        def call(a, b, grid_size=None, **kw):
            try:
                return plain(a, b, grid_size=grid_size, **kw)
            except shapely.errors.GEOSException:
                a, b = (shapely.make_valid(v, method="structure", keep_collapsed=False) for v in (a, b))
                for grid in (1e-4, 1e-3, 1e-2):
                    try:
                        return plain(a, b, grid_size=grid, **kw)
                    except shapely.errors.GEOSException:
                        continue
                for swell in (1e-3, 7e-3, 3e-2):             # an outline a little larger has no corners in common with the other
                    try:
                        return plain(a, shapely.buffer(b, swell, join_style="mitre"), grid_size=grid_size, **kw)
                    except shapely.errors.GEOSException:
                        continue
                raise

        def method(self, other, grid_size=None):             # geometries take a short cut past the functions
            return call(self, other, grid_size=grid_size)

        call.forgiving = True
        setattr(shapely, name, call)
        setattr(shapely.geometry.base.BaseGeometry, name, functools.wraps(getattr(shapely.geometry.base.BaseGeometry, name))(method))

    for name in ("difference", "intersection", "union"):
        wrap(name)


_forgiving()
