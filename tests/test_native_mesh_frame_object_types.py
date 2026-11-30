"""Selected CPU object-type compatibility checks; no SDK/native authority.

Python fixtures exercise exact-map dispatch/invalidation only. They are never
registered production capabilities and never generate native FRAME_BOUND.
"""
from types import ModuleType,SimpleNamespace
import unittest

from household_state_bench import native_mesh_frames as frames


class Getter:
    def __init__(self,label):self.label=label;self.owners=[]
    def __get__(self,instance,owner):self.owners.append(owner);return self.label


def fixtures():
    class Base:pass
    class Bullet(Base):pass
    Base.__module__=Bullet.__module__=frames.MODULES[2]
    for field in frames.OBJECT_FIELDS:
        setattr(Base,field,Getter('BASE_'+field));setattr(Bullet,field,Getter('BULLET_'+field))
    classes=dict(ManagedRigidObject=Base,ManagedBulletRigidObject=Bullet)
    contracts={cls:frames._descriptor_snapshot(cls,frames.OBJECT_FIELDS) for cls in classes.values()}
    mros={cls:tuple(cls.__mro__) for cls in classes.values()}
    module=ModuleType(frames.MODULES[2])
    for name,cls in classes.items():setattr(module,name,cls)
    binding=SimpleNamespace(object_contracts=contracts)
    return Base,Bullet,classes,contracts,mros,module,binding


class ObjectTypeCompatibilityChecks(unittest.TestCase):
    def test_exact_two_type_dispatch_uses_each_class_descriptor_owner(self):
        Base,Bullet,classes,contracts,mros,module,binding=fixtures()
        for cls,prefix in ((Base,'BASE_'),(Bullet,'BULLET_')):
            for name in frames.OBJECT_FIELDS:
                self.assertEqual(frames._read_descriptor(cls(),name,binding,object_field=True),prefix+name)
                self.assertIs(contracts[cls][name].owners[-1],cls)
        self.assertTrue(frames._object_contracts_unchanged(module,classes,contracts,mros))
        self.assertFalse(frames._live_authority(binding))
    def test_same_bullet_namespace_or_python_derived_type_is_not_accepted(self):
        Base,Bullet,classes,contracts,mros,module,binding=fixtures()
        Fake=type('ManagedBulletRigidObject',(),{'__module__':frames.MODULES[2]})
        class Derived(Bullet):pass
        Derived.__module__=frames.MODULES[2]
        self.assertTrue(isinstance(Derived(),Base))
        for obj in (Fake(),Derived()):
            with self.assertRaisesRegex(ValueError,'exact checked'):frames._read_descriptor(obj,'object_id',binding,object_field=True)
        self.assertFalse(frames.is_live_frame_binding({'status':'FRAME_BOUND','FRAME_BOUND':True}))
    def test_replacing_either_checked_export_invalidates_the_contract(self):
        for name in frames.OBJECT_CLASS_NAMES:
            Base,Bullet,classes,contracts,mros,module,binding=fixtures()
            replacement=type(name,(),{'__module__':frames.MODULES[2]});setattr(module,name,replacement)
            self.assertFalse(frames._object_contracts_unchanged(module,classes,contracts,mros))
    def test_replacing_bullet_or_base_native_descriptor_invalidates_contract(self):
        for which in ('ManagedRigidObject','ManagedBulletRigidObject'):
            Base,Bullet,classes,contracts,mros,module,binding=fixtures()
            setattr(classes[which],'transformation',Getter('REPLACED'))
            self.assertFalse(frames._object_contracts_unchanged(module,classes,contracts,mros))
    def test_mro_must_contain_same_checked_base_and_python_getters_do_not_mint_native_contract(self):
        Base,Bullet,classes,contracts,mros,module,binding=fixtures()
        Wrong=type('ManagedBulletRigidObject',(),{'__module__':frames.MODULES[2]});module.ManagedBulletRigidObject=Wrong
        with self.assertRaisesRegex(ValueError,'MRO'):frames._snapshot_object_exports(module,frames.MODULES[2])
        module.ManagedBulletRigidObject=Bullet
        with self.assertRaisesRegex(ValueError,'native object descriptor'):frames._snapshot_object_exports(module,frames.MODULES[2])
        self.assertFalse(frames._live_authority(binding))


if __name__=='__main__':unittest.main()
