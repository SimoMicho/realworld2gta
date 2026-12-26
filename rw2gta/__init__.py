"""RealWorld2GTA: real-world locations to GTA V Legacy single-player maps."""
__version__ = "0.8.6-test"


def _forgiving() -> None:
    """Real outlines are sometimes so close to each other that GEOS gives up. Then a grid of a tenth of a millimetre, or a
    millimetre, solves it. Without this one bad pair of outlines would lose the whole map."""
    import functools

    import numpy as np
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

    precise, together = shapely.set_precision, shapely.union_all
    if getattr(precise, "forgiving", False):
        return

    def snapped(g, grid, **kw):
        """One geometry on a grid. Each repair changes the outline by less than the grid."""
        repairs = (lambda: g, lambda: shapely.make_valid(g, method="structure", keep_collapsed=False), lambda: shapely.buffer(g, 0),
                   lambda: shapely.buffer(g, grid / 20, join_style="mitre"), lambda: shapely.buffer(g, -grid / 20, join_style="mitre"),
                   lambda: shapely.make_valid(precise(g, grid, mode="pointwise"), method="structure", keep_collapsed=False))
        for repair in repairs:
            try:
                return precise(repair(), grid, **kw)
            except shapely.errors.GEOSException:
                continue
        return repairs[-1]()                                 # its points are on the grid, only new crossings may not be

    @functools.wraps(precise)
    def set_precision(geometry, grid_size, mode="valid_output", **kw):
        try:
            return precise(geometry, grid_size, mode=mode, **kw)
        except shapely.errors.GEOSException:
            if isinstance(geometry, shapely.Geometry):
                return snapped(geometry, grid_size, mode=mode)
            many = np.asarray(geometry, object)
            out = np.empty(many.shape, object)
            for i, g in np.ndenumerate(many):
                out[i] = None if g is None else snapped(g, grid_size, mode=mode)
            return out

    @functools.wraps(together)
    def union_all(geometries, grid_size=None, axis=None, **kw):
        for grid in (grid_size, 1e-4, 1e-3, 1e-2):
            try:
                return together(geometries, grid_size=grid, axis=axis, **kw)
            except shapely.errors.GEOSException:
                geometries = shapely.make_valid(np.asarray(geometries, object), method="structure", keep_collapsed=False)
        return together(geometries, grid_size=grid_size, axis=axis, **kw)

    set_precision.forgiving = True
    shapely.set_precision, shapely.union_all = set_precision, union_all


_forgiving()
