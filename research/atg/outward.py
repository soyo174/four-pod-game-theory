"""A precommitted double shield beats all commands ending the penultimate
turn at an outward angle >=15 degrees, from every compatible public start.
Only simple rational inequalities; the proof explains how they are used.
"""
from fractions import Fraction as Q
from open_finish import sine,cosine,down,up
from contact_bounds import R,EPS,F


def verify():
    assert cosine(Q("36.5"))[0]>Q(".8")
    assert sine(Q("36.5"))[1]<Q(".6")
    assert 200*sine(3)[1]<11
    # f>0. s=240+a, y<=.75a, d=(s h-y|k|).
    assert Q(".986")**2+Q(".165")**2<1
    for a in (Q(".8"),Q(200)):
        assert (12+Q(".75")*a)**2<Q(".2")*a*(800+788)
        assert (800-a)**2+(12+Q(".75")*a)**2<800**2
    assert 800*Q(".986")>=788
    assert Q(".986")*240-120*Q(".165")>132
    assert Q(20,11)*(Q(".986")**2-Q(".75")*Q(".165"))>Q("1.53")
    assert Q("1.53")*Q(".8")>1
    assert int(F*Q(".53")*240)>=108
    J1=Q(20,11)*440
    assert J1==800
    assert down(196+J1/10+EPS+Q(".5"))==276 and int(F*J1/10)==68
    # Last step. Y stays negative, w<=11. J0<=1030/11.
    assert 6776-11>6764
    assert 200-108==92
    assert Q(10,11)*(92+11)<94 and 94+120==214
    assert down(276+68+Q(214,10)+EPS+Q(".5"))==365
    assert -604+92==-512
    # f=0. The ordinary or shielded final A has s in [204,404].
    t=Q(".001")
    assert (800-204*t)**2+(12+200*t)**2<800**2
    assert 800-404*t>Q(".999")*800 and (12+200*t)<Q(".016")*800
    assert Q(".999")*204-200*Q(".016")>Q(".98")*204
    assert Q(".999")*(1-t)*Q(".98")*Q(20,11)>1
    assert 204*Q(".999")*(1-t)*Q(".98")>199
    # d<=s+11*.016. For shielded A there is no acceleration.
    assert Q(20,11)*(404+11*Q(".016"))/10<74
    assert down(196+204+EPS+Q(".5"))==400
    # Also stay well away from every other pod, gate or singularity.
    assert 6764-2*81-69-22>6400 and 6764-205>6400
    assert 512**2+6765**2>400**2+6764**2
    return dict(min_angle=15,amax_x=-512,amin_y=6765,bmax_x=400,bmax_y=6764,
                B_win_squared_margin=512**2+6765**2-400**2-6764**2,
                gap_coefficient=1)


if __name__=="__main__":
    print(verify())
