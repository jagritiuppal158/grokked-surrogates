import numpy as np
import pytest
from src.data.verify_reference import verify_equation_sample


def test_reference_equation_reproduction(tmp_path):
    X=np.array([[1.,2.],[2.,3.]])
    y=X[:,0]*X[:,1]
    p=tmp_path/"source.npz"; np.savez(p,X=X,y=y)
    spec={"fn":lambda z:z[:,0]*z[:,1]}
    assert verify_equation_sample(spec,p)["verified"]


def test_reference_mismatch_fails(tmp_path):
    X=np.array([[1.,2.]])
    p=tmp_path/"source.npz"; np.savez(p,X=X,y=np.array([99.]))
    with pytest.raises(ValueError): verify_equation_sample({"fn":lambda z:z[:,0]*z[:,1]},p)
